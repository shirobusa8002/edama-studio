from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.activations import ACT2FN

from edama_ft.int4_cache import (
    build_cache_fingerprint,
    build_expected_layout,
    is_int4_cache_enabled,
    try_load_int4_cache,
    try_save_int4_cache,
)
from edama_ft.routed_experts import QuantizedExperts, pinned_empty


def _mps_budget_gib(requested: float | None) -> float:
    """Budget remaining in Metal's recommended working set before loading the model."""
    available = max(0, torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()) / (1024**3)
    return available if requested is None else max(0.0, min(available, float(requested)))

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _iter_safetensors_sequential(shard_path: Path):
    # Sort tensors by physical file offset and read sequentially via a 16 MiB buffer to avoid 4 KB 9P mmap faults and HDD seeks.
    with shard_path.open("rb", buffering=16 * 1024 * 1024) as fh:
        header_size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_size).decode("utf-8"))
        data_base = 8 + header_size
        items = [
            (k, meta)
            for k, meta in header.items()
            if k != "__metadata__" and not k.startswith("mtp.")
        ]
        items.sort(key=lambda kv: int(kv[1]["data_offsets"][0]))
        cur_pos = data_base
        for key, meta in items:
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            target_pos = data_base + start
            if target_pos != cur_pos:
                fh.seek(target_pos)
                cur_pos = target_pos
            nbytes = end - start
            dt = _SAFETENSORS_DTYPES[meta["dtype"]]
            shape = tuple(int(d) for d in meta["shape"])
            if nbytes == 0:
                yield key, torch.empty(shape, dtype=dt)
                continue
            raw = torch.empty(nbytes, dtype=torch.uint8)
            view = memoryview(raw.numpy())
            read_so_far = 0
            while read_so_far < nbytes:
                chunk = fh.readinto(view[read_so_far:])
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {key} from {shard_path}")
                read_so_far += chunk
            cur_pos += nbytes
            yield key, raw.view(dt).reshape(shape)

EXPERT_SINGLE_RE = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mixer\.experts\.(?P<expert>\d+)\.(?P<proj>up_proj|down_proj)\.weight$"
)
EXPERT_PACKED_RE = re.compile(
    r"^model\.layers\.(?P<layer>\d+)\.mixer\.experts\.(?P<proj>up_proj|down_proj)$"
)
FP32_STRICT_SUFFIXES = (
    "mixer.gate.weight",
    "mixer.gate.e_score_correction_bias",
)


def effective_group_size(in_dim: int, group_size: int = 64) -> int:
    g = math.gcd(in_dim, group_size)
    if g < 2 or g % 2 != 0:
        raise ValueError(
            f"Cannot pack INT4 symmetrically for in_dim={in_dim} with group_size={group_size} (gcd={g})."
        )
    return g


def quantize_int4_per_group(
    weight_2d: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight_2d.ndim != 2:
        raise ValueError(f"Expected 2D expert matrix, got shape {tuple(weight_2d.shape)}")
    out_dim, in_dim = weight_2d.shape
    g = effective_group_size(in_dim, group_size)
    n_groups = in_dim // g
    w = weight_2d.float().reshape(out_dim, n_groups, g)
    amax = w.abs().amax(dim=-1)
    scale = (amax / 7.0).clamp(min=1e-8)
    q = torch.round(w / scale.unsqueeze(-1)).clamp(-8, 7).to(torch.int16) + 8
    u = q.to(torch.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).contiguous()
    return packed, scale.to(torch.bfloat16).contiguous()


def dequantize_int4_per_group(
    packed: torch.Tensor,
    scale: torch.Tensor,
    target_device: torch.device,
    target_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    p = packed.to(device=target_device, non_blocking=True)
    s = scale.to(device=target_device, dtype=target_dtype, non_blocking=True)
    unpacked = torch.stack((p & 0x0F, p >> 4), dim=-1).to(dtype=target_dtype).reshape(*s.shape, -1)
    unpacked.sub_(8.0).mul_(s.unsqueeze(-1))
    return unpacked.reshape(*s.shape[:-1], -1)


class Int4NemotronHExperts(QuantizedExperts):
    # Deliberately avoid attribute/submodule names 'up_proj'/'down_proj' so PEFT only adapts shared_experts.
    def __init__(
        self,
        config,
        group_size: int = 64,
        storage_device: torch.device | str = "cpu",
        pin_memory: bool = False,
        expert_chunk_size: int = 8,
    ) -> None:
        super().__init__()
        self.num_experts = int(config.n_routed_experts)
        self.input_dim = int(config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        self._is_relu2 = config.mlp_hidden_act == "relu2"
        self.act_fn = ACT2FN[config.mlp_hidden_act]
        self.group_size = int(group_size)
        self.expert_chunk_size = max(1, int(expert_chunk_size))
        self.g_up = effective_group_size(self.input_dim, self.group_size)
        self.g_down = effective_group_size(self.intermediate_dim, self.group_size)

        dev = torch.device(storage_device)
        use_pin = bool(pin_memory and dev.type == "cpu" and torch.cuda.is_available())

        def _alloc(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return pinned_empty(shape, dtype) if use_pin else torch.empty(shape, dtype=dtype, device=dev)

        n_up_groups = self.input_dim // self.g_up
        n_down_groups = self.intermediate_dim // self.g_down
        self.register_buffer(
            "up_packed",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups, self.g_up // 2), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "up_scales",
            _alloc((self.num_experts, self.intermediate_dim, n_up_groups), torch.bfloat16),
            persistent=True,
        )
        self.register_buffer(
            "down_packed",
            _alloc((self.num_experts, self.input_dim, n_down_groups, self.g_down // 2), torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "down_scales",
            _alloc((self.num_experts, self.input_dim, n_down_groups), torch.bfloat16),
            persistent=True,
        )
        self.storage_device_str = str(dev)
        self.is_pinned = use_pin

    @torch.no_grad()
    def load_expert_weight(
        self,
        expert_idx: int,
        proj_name: str,
        weight_2d: torch.Tensor,
        quant_device: torch.device,
    ) -> None:
        packed, scale = quantize_int4_per_group(
            weight_2d.to(device=quant_device, dtype=torch.float32),
            group_size=self.group_size,
        )
        if proj_name == "up_proj":
            self.up_packed[expert_idx].copy_(packed)
            self.up_scales[expert_idx].copy_(scale)
        elif proj_name == "down_proj":
            self.down_packed[expert_idx].copy_(packed)
            self.down_scales[expert_idx].copy_(scale)
        else:
            raise ValueError(f"Unsupported expert projection name: {proj_name!r}")

    dequantize = staticmethod(dequantize_int4_per_group)

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.up_packed, self.up_scales, self.down_packed, self.down_scales


def _resolve_model_dir(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.is_dir():
        return path
    return Path(snapshot_download(repo_id=model_name_or_path, repo_type="model"))


def _list_checkpoint_shards(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    single_path = model_dir / "model.safetensors"
    if index_path.is_file():
        wm: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return [model_dir / name for name in sorted(set(wm.values()))]
    if single_path.is_file():
        return [single_path]
    raise FileNotFoundError(f"No model.safetensors or index found in {model_dir}")


def _set_nested_tensor(
    root: nn.Module,
    key: str,
    tensor: torch.Tensor,
    target_device: torch.device,
) -> None:
    parts = key.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    attr = parts[-1]
    keep_fp32 = any(key.endswith(suffix) for suffix in FP32_STRICT_SUFFIXES)
    dst_dtype = torch.float32 if keep_fp32 else torch.bfloat16
    materialized = tensor.to(device=target_device, dtype=dst_dtype).contiguous()
    if attr in parent._parameters:
        existing = parent._parameters[attr]
        req_grad = False if existing is None else existing.requires_grad
        param = nn.Parameter(materialized, requires_grad=req_grad)
        param._is_hf_initialized = True
        parent._parameters[attr] = param
    elif attr in parent._buffers:
        parent._buffers[attr] = materialized
    else:
        raise KeyError(f"Unexpected non-expert key not present on meta model: {key}")


def _estimate_per_moe_layer_bytes(config, group_size: int) -> int:
    num_e = int(config.n_routed_experts)
    in_dim = int(config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size)
    inter_dim = int(config.moe_intermediate_size)
    g_up = effective_group_size(in_dim, group_size)
    g_down = effective_group_size(inter_dim, group_size)
    up_packed = num_e * inter_dim * (in_dim // 2)
    up_scales = num_e * inter_dim * (in_dim // g_up) * 2
    down_packed = num_e * in_dim * (inter_dim // 2)
    down_scales = num_e * in_dim * (inter_dim // g_down) * 2
    return up_packed + up_scales + down_packed + down_scales


def _estimate_non_expert_bytes(model: nn.Module) -> int:
    total = 0
    seen_ptrs: set[int] = set()
    for name, p in model.named_parameters():
        if ".mixer.experts." in name:
            continue
        if id(p) in seen_ptrs:
            continue
        seen_ptrs.add(id(p))
        elem = 4 if any(name.endswith(s) for s in FP32_STRICT_SUFFIXES) else 2
        total += p.numel() * elem
    for name, b in model.named_buffers():
        if ".mixer.experts." in name:
            continue
        elem = 4 if any(name.endswith(s) for s in FP32_STRICT_SUFFIXES) else 2
        total += b.numel() * elem
    return total


def _apply_hub_kernels_if_cuda(target_dev: torch.device) -> dict[str, str]:
    import sys

    if target_dev.type != "cuda":
        return {}
    from edama_ft.train_lora import activate_hub_mamba_kernels, enforce_single_gpu0

    enforce_single_gpu0()
    mh_name = "transformers.models.nemotron_h.modeling_nemotron_h"
    if mh_name in sys.modules and "mamba_ssm" not in sys.modules:
        return {}
    return activate_hub_mamba_kernels()


def load_compact_edama_model(
    model_name_or_path: str,
    vram_budget_gib: float | None = None,
    low_vram: bool = True,
    group_size: int = 64,
    headroom_gib: float = 6.5,
    device_index: int = 0,
    compute_device: str | torch.device | None = None,
) -> NemotronHForCausalLM:
    if compute_device is not None:
        target_dev = torch.device(compute_device)
    else:
        target_dev = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else "cpu")

    if target_dev.type == "cuda":
        if device_index != 0:
            raise RuntimeError(f"Only device_index=0 is permitted, got {device_index}.")
        from edama_ft.train_lora import enforce_single_gpu0

        enforce_single_gpu0()
        free_gib = torch.cuda.mem_get_info(device_index)[0] / (1024**3)
        # A budget above the free VRAM would push the last layers into slow shared memory.
        effective_budget_gib = free_gib if vram_budget_gib is None else min(free_gib, float(vram_budget_gib))
    elif target_dev.type == "mps":
        effective_budget_gib = _mps_budget_gib(vram_budget_gib)
    else:
        effective_budget_gib = 16.0 if vram_budget_gib is None else float(vram_budget_gib)

    model_dir = _resolve_model_dir(model_name_or_path)
    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    config._attn_implementation = "sdpa"
    config.use_cache = False

    # causal_conv1d hub kernel requires channel-last stride multiples of 8 (satisfied by edama's mamba_num_heads=64).
    use_hub_kernels = target_dev.type == "cuda" and (int(getattr(config, "mamba_num_heads", 0)) % 8 == 0)
    active_kernels = _apply_hub_kernels_if_cuda(target_dev) if use_hub_kernels else {}

    if target_dev.type == "cuda" and (not low_vram or effective_budget_gib >= 68.0):
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            device_map={"": device_index},
            low_cpu_mem_usage=True,
            experts_implementation="grouped_mm",
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        torch.cuda.empty_cache()
        model._compact_moe_info = {
            "mode": "bf16_full",
            "model_dir": str(model_dir),
            "effective_budget_gib": effective_budget_gib,
            "gpu_moe_layers": 0,
            "cpu_moe_layers": 0,
        }
        print(
            f"[compact-moe] loaded full BF16 ({effective_budget_gib:.2f} GiB budget) "
            f"| kernels={active_kernels or 'reference'} "
            f"| free_vram={torch.cuda.mem_get_info(device_index)[0] / (1024**3):.2f} GiB",
            flush=True,
        )
        return model

    # Import NemotronHForCausalLM after hub Mamba kernels are registered so fast paths bind cleanly.
    from transformers import NemotronHForCausalLM

    with torch.device("meta"):
        model = NemotronHForCausalLM(config)

    non_expert_bytes = _estimate_non_expert_bytes(model)
    per_moe_bytes = _estimate_per_moe_layer_bytes(config, group_size=group_size)
    moe_layer_ids = [idx for idx, btype in enumerate(config.layers_block_type) if btype == "moe"]

    if non_expert_bytes > (1024**3) and target_dev.type == "cuda" and effective_budget_gib < 14.0:
        raise RuntimeError(
            f"VRAM budget {effective_budget_gib:.2f} GiB is below the 14.0 GiB minimum for edama-31b low-VRAM loading."
        )

    eff_headroom_gib = 0.0 if (non_expert_bytes < 100 * (1024**2) and effective_budget_gib < 1.0) else headroom_gib
    avail_for_moe_bytes = max(0.0, (effective_budget_gib - eff_headroom_gib) * (1024**3) - non_expert_bytes)
    num_gpu_moe = min(len(moe_layer_ids), int(avail_for_moe_bytes // max(1, per_moe_bytes)))
    gpu_moe_set = set(moe_layer_ids[:num_gpu_moe]) if target_dev.type in ("cuda", "mps") else set()

    quant_dev = target_dev
    experts_by_layer: dict[int, Int4NemotronHExperts] = {}
    loaded_slots: dict[int, set[tuple[int, str]]] = {}
    for layer_idx in moe_layer_ids:
        on_gpu = layer_idx in gpu_moe_set
        storage_dev = target_dev if on_gpu else torch.device("cpu")
        mod = Int4NemotronHExperts(
            config,
            group_size=group_size,
            storage_device=storage_dev,
            pin_memory=(not on_gpu and target_dev.type == "cuda"),
        )
        model.model.layers[layer_idx].mixer.experts = mod
        experts_by_layer[layer_idx] = mod
        loaded_slots[layer_idx] = set()

    shards = _list_checkpoint_shards(model_dir)
    cache_enabled = is_int4_cache_enabled()
    cache_layout = None
    cache_fingerprint = None
    cache_hit = False
    if cache_enabled:
        try:
            cache_layout = build_expected_layout(model, experts_by_layer, config, FP32_STRICT_SUFFIXES)
            cache_fingerprint = build_cache_fingerprint(
                model_dir, shards, config, group_size, cache_layout, FP32_STRICT_SUFFIXES
            )
            cache_hit = try_load_int4_cache(
                model,
                experts_by_layer,
                loaded_slots,
                model_dir,
                shards,
                config,
                group_size,
                target_dev,
                FP32_STRICT_SUFFIXES,
                _set_nested_tensor,
                layout=cache_layout,
                fingerprint=cache_fingerprint,
            )
        except Exception as exc:
            print(f"[compact-moe] INT4 cache setup skipped ({exc}); falling back to shard streaming", flush=True)
            cache_layout = None
            cache_fingerprint = None
            cache_hit = False

    non_expert_keys: list[str] = []
    if not cache_hit:
        for shard_idx, shard_path in enumerate(shards, start=1):
            for raw_key, raw_tensor in _iter_safetensors_sequential(shard_path):
                norm_key = "model." + raw_key[len("backbone.") :] if raw_key.startswith("backbone.") else raw_key
                m_single = EXPERT_SINGLE_RE.match(norm_key)
                if m_single:
                    l_idx = int(m_single.group("layer"))
                    e_idx = int(m_single.group("expert"))
                    proj = m_single.group("proj")
                    if l_idx in experts_by_layer:
                        experts_by_layer[l_idx].load_expert_weight(e_idx, proj, raw_tensor, quant_dev)
                        loaded_slots[l_idx].add((e_idx, proj))
                    del raw_tensor
                    continue
                m_packed = EXPERT_PACKED_RE.match(norm_key)
                if m_packed:
                    l_idx = int(m_packed.group("layer"))
                    proj = m_packed.group("proj")
                    if l_idx in experts_by_layer:
                        for e_idx in range(raw_tensor.shape[0]):
                            experts_by_layer[l_idx].load_expert_weight(e_idx, proj, raw_tensor[e_idx], quant_dev)
                            loaded_slots[l_idx].add((e_idx, proj))
                    del raw_tensor
                    continue
                _set_nested_tensor(model, norm_key, raw_tensor, target_dev)
                non_expert_keys.append(norm_key)
                del raw_tensor
            if target_dev.type == "cuda":
                torch.cuda.empty_cache()
            if len(shards) > 1:
                print(f"[compact-moe] streamed shard {shard_idx}/{len(shards)}: {shard_path.name}", flush=True)

    if config.tie_word_embeddings and model.lm_head.weight.is_meta:
        model.tie_weights()

    meta_left = [n for n, p in model.named_parameters() if p.is_meta] + [
        n for n, b in model.named_buffers() if b.is_meta
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain after streaming load: {meta_left[:10]}")
    for l_idx, slots in loaded_slots.items():
        expected = int(config.n_routed_experts) * 2
        if len(slots) != expected:
            raise RuntimeError(f"MoE layer {l_idx} populated {len(slots)}/{expected} expert tensors.")

    for p in model.parameters():
        p.requires_grad_(False)

    if cache_enabled and not cache_hit and cache_layout is not None:
        try_save_int4_cache(
            model,
            experts_by_layer,
            non_expert_keys,
            model_dir,
            shards,
            config,
            group_size,
            FP32_STRICT_SUFFIXES,
            layout=cache_layout,
            expected_fingerprint=cache_fingerprint,
        )

    info: dict[str, Any] = {
        "mode": "int4_moe_compact",
        "model_dir": str(model_dir),
        "group_size": group_size,
        "effective_budget_gib": effective_budget_gib,
        "headroom_gib": eff_headroom_gib,
        "non_expert_gib": non_expert_bytes / (1024**3),
        "per_moe_layer_gib": per_moe_bytes / (1024**3),
        "gpu_moe_layers": len(gpu_moe_set),
        "cpu_moe_layers": len(moe_layer_ids) - len(gpu_moe_set),
        "total_moe_layers": len(moe_layer_ids),
        "int4_cache_enabled": cache_enabled,
        "loaded_from_int4_cache": cache_hit,
    }
    model._compact_moe_info = info
    extra = (
        f" | alloc={torch.cuda.memory_allocated(device_index) / (1024**3):.2f}GiB"
        f" free={torch.cuda.mem_get_info(device_index)[0] / (1024**3):.2f}GiB"
        if target_dev.type == "cuda"
        else ""
    )
    print(
        f"[compact-moe] ready: budget={effective_budget_gib:.2f}GiB non_expert={info['non_expert_gib']:.2f}GiB "
        f"moe_gpu={info['gpu_moe_layers']}/{info['total_moe_layers']} moe_cpu={info['cpu_moe_layers']} "
        f"({info['per_moe_layer_gib']:.3f}GiB/layer) kernels={active_kernels or 'reference'}{extra}",
        flush=True,
    )
    return model
