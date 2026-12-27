"""Opt-in local user cache for prequantized INT4 compact MoE weights using sharded safetensors."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

if os.name == "nt":
    import msvcrt

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

CACHE_FORMAT = "edama_compact_int4_safetensors_v1"
CACHE_SCHEMA_VERSION = 1
EXPERT_ATTRS: tuple[str, ...] = ("up_packed", "up_scales", "down_packed", "down_scales")

_ENABLED_VALUES = frozenset({"1", "true", "yes", "on"})
_SHARD_NAME_RE = re.compile(r"^(dense_\d{4}|expert_L\d+)\.safetensors$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_SHARD_SAMPLE_BYTES = 4096
_DENSE_SHARD_LIMIT_BYTES = 512 * 1024 * 1024

_DTYPE_TO_CODE: dict[torch.dtype, str] = {
    torch.uint8: "U8",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
}
_CODE_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


@dataclass(frozen=True)
class ExpectedLayout:
    dense: dict[str, tuple[str, tuple[int, ...]]]
    required_dense: frozenset[str]
    optional_dense: frozenset[str]
    experts: dict[str, tuple[int, str, str, tuple[int, ...]]]
    layout_sha256: str


def is_int4_cache_enabled() -> bool:
    return os.environ.get("EDAMA_INT4_CACHE", "").strip().lower() in _ENABLED_VALUES


def default_cache_root() -> Path:
    if os.name != "nt":
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg and Path(xdg).is_absolute():
            return Path(xdg) / "edama-studio" / "int4-cache"
    return Path.home() / ".cache" / "edama-studio" / "int4-cache"


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant in cache manifest: {token!r}")


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink for {label}: {path}")


def _nbytes(dtype_code: str, shape: tuple[int, ...]) -> int:
    return math.prod(shape, start=1) * _CODE_TO_DTYPE[dtype_code].itemsize


def _tensor_sha256(tensor: torch.Tensor) -> str:
    if tensor.numel() == 0:
        return hashlib.sha256(b"").hexdigest()
    t = tensor if tensor.is_contiguous() else tensor.contiguous()
    return hashlib.sha256(memoryview(t.reshape(-1).view(torch.uint8).numpy())).hexdigest()


def build_expected_layout(
    model: nn.Module,
    experts_by_layer: dict[int, nn.Module],
    config: Any,
    fp32_strict_suffixes: tuple[str, ...],
) -> ExpectedLayout:
    dense: dict[str, tuple[str, tuple[int, ...]]] = {}
    required_dense: set[str] = set()

    for name, tensor in (*model.named_parameters(remove_duplicate=False), *model.named_buffers(remove_duplicate=False)):
        if ".mixer.experts." in name or name in dense:
            continue
        dst_dtype = torch.float32 if any(name.endswith(s) for s in fp32_strict_suffixes) else torch.bfloat16
        dense[name] = (_DTYPE_TO_CODE[dst_dtype], tuple(int(d) for d in tensor.shape))
        if tensor.is_meta:
            required_dense.add(name)

    optional_dense: set[str] = set()
    if bool(getattr(config, "tie_word_embeddings", False)) and "lm_head.weight" in dense:
        optional_dense.add("lm_head.weight")
        required_dense.discard("lm_head.weight")

    experts: dict[str, tuple[int, str, str, tuple[int, ...]]] = {}
    for layer_idx in sorted(experts_by_layer):
        mod = experts_by_layer[layer_idx]
        for attr in EXPERT_ATTRS:
            buf = getattr(mod, attr)
            if buf.dtype not in _DTYPE_TO_CODE:
                raise ValueError(f"Unsupported expert buffer dtype {buf.dtype} at layer {layer_idx}.{attr}")
            key = f"model.layers.{layer_idx}.mixer.experts.{attr}"
            experts[key] = (layer_idx, attr, _DTYPE_TO_CODE[buf.dtype], tuple(int(d) for d in buf.shape))

    records = [
        [k, dense[k][0], list(dense[k][1])] for k in sorted(dense)
    ] + [
        [k, experts[k][2], list(experts[k][3])] for k in sorted(experts)
    ]
    return ExpectedLayout(
        dense=dense,
        required_dense=frozenset(required_dense),
        optional_dense=frozenset(optional_dense),
        experts=experts,
        layout_sha256=hashlib.sha256(_canonical_json(records)).hexdigest(),
    )


if os.name == "nt":
    class _FILE_BASIC_INFO(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_int64),
            ("LastAccessTime", ctypes.c_int64),
            ("LastWriteTime", ctypes.c_int64),
            ("ChangeTime", ctypes.c_int64),
            ("FileAttributes", ctypes.c_uint32),
        ]

    class _FILE_ID_INFO(ctypes.Structure):
        _fields_ = [
            ("VolumeSerialNumber", ctypes.c_uint64),
            ("FileId", ctypes.c_ubyte * 16),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetFileInformationByHandleEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    _kernel32.GetFileInformationByHandleEx.restype = ctypes.c_int


def _os_change_identity(fh: Any, st: os.stat_result) -> dict[str, Any] | None:
    """Return an OS-level change identifier for an open file handle, or None if unavailable.

    Limits: metadata change timestamps can collide within one filesystem clock tick, and privileged
    attribute manipulation, raw disk writes, or virtual/network filesystems that omit ChangeTime/ctime
    updates are outside what metadata-only checks can guarantee without hashing all shard bytes.
    """
    if os.name == "nt":
        try:
            handle = msvcrt.get_osfhandle(fh.fileno())
            basic = _FILE_BASIC_INFO()
            if not _kernel32.GetFileInformationByHandleEx(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
                return None
            change_time = int(basic.ChangeTime)
            if change_time <= 0:
                return None
            fid = _FILE_ID_INFO()
            if _kernel32.GetFileInformationByHandleEx(handle, 18, ctypes.byref(fid), ctypes.sizeof(fid)):
                vol = int(fid.VolumeSerialNumber)
                file_id = bytes(fid.FileId).hex()
                if vol != 0 or any(fid.FileId):
                    return {"kind": "nt_handle", "vol": vol, "file_id": file_id, "change_time": change_time}
            if int(st.st_ino) != 0:
                return {
                    "kind": "nt_stat_basic",
                    "dev": int(st.st_dev),
                    "ino": int(st.st_ino),
                    "change_time": change_time,
                }
            return None
        except OSError:
            return None

    ino = int(st.st_ino)
    ctime_ns = int(st.st_ctime_ns)
    if ino <= 0 or ctime_ns <= 0:
        return None
    return {
        "kind": "posix_stat",
        "dev": int(st.st_dev),
        "ino": ino,
        "ctime_ns": ctime_ns,
    }


def _shard_identity(model_dir: Path, shard_path: Path) -> dict[str, Any]:
    rel = shard_path.relative_to(model_dir)
    if ".." in rel.parts:
        raise ValueError(f"Shard path escapes model_dir: {shard_path}")
    with shard_path.open("rb") as fh:
        st = os.fstat(fh.fileno())
        file_size = int(st.st_size)
        if file_size < 8:
            raise ValueError(f"Safetensors shard too small: {shard_path.name}")
        os_change_id = _os_change_identity(fh, st)
        if os_change_id is None:
            raise ValueError(f"Reliable OS change identifier unavailable for {shard_path.name}")
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise EOFError(f"Short read on header size of {shard_path.name}")
        header_size = struct.unpack("<Q", raw_len)[0]
        if header_size == 0 or header_size > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_size > file_size:
            raise ValueError(f"Invalid safetensors header size ({header_size}) in {shard_path.name}")
        header_bytes = fh.read(header_size)
        if len(header_bytes) != header_size:
            raise EOFError(f"Short read on header of {shard_path.name}")
        if not isinstance(json.loads(header_bytes.decode("utf-8")), dict):
            raise ValueError(f"Invalid safetensors header in {shard_path.name}")
        data_size = file_size - (8 + header_size)
        sample = hashlib.sha256()
        if data_size <= 2 * _SHARD_SAMPLE_BYTES:
            if data_size > 0:
                sample.update(fh.read(data_size))
        else:
            sample.update(fh.read(_SHARD_SAMPLE_BYTES))
            fh.seek(file_size - _SHARD_SAMPLE_BYTES)
            sample.update(fh.read(_SHARD_SAMPLE_BYTES))
    return {
        "name": rel.as_posix(),
        "size": file_size,
        "mtime_ns": int(st.st_mtime_ns),
        "os_change_id": os_change_id,
        "header_sha256": hashlib.sha256(header_bytes).hexdigest(),
        "sample_sha256": sample.hexdigest(),
    }


def build_cache_fingerprint(
    model_dir: Path,
    shards: list[Path],
    config: Any,
    group_size: int,
    layout: ExpectedLayout,
    fp32_strict_suffixes: tuple[str, ...],
) -> dict[str, Any]:
    index_path = model_dir / "model.safetensors.index.json"
    index_sha256 = hashlib.sha256(index_path.read_bytes()).hexdigest() if index_path.is_file() else None
    layers_block_type = getattr(config, "layers_block_type", None)
    return {
        "format": CACHE_FORMAT,
        "schema_version": CACHE_SCHEMA_VERSION,
        "group_size": int(group_size),
        "dense_dtype": "BF16",
        "packed_dtype": "U8",
        "scale_dtype": "BF16",
        "fp32_strict_suffixes": list(fp32_strict_suffixes),
        "model_dir": str(model_dir.resolve()),
        "config": {
            "model_type": str(getattr(config, "model_type", "")),
            "vocab_size": int(getattr(config, "vocab_size", 0)),
            "hidden_size": int(getattr(config, "hidden_size", 0)),
            "num_hidden_layers": int(getattr(config, "num_hidden_layers", 0)),
            "layers_block_type": list(layers_block_type) if layers_block_type is not None else [],
            "n_routed_experts": int(getattr(config, "n_routed_experts", 0)),
            "moe_latent_size": (
                None if getattr(config, "moe_latent_size", None) is None else int(config.moe_latent_size)
            ),
            "moe_intermediate_size": int(getattr(config, "moe_intermediate_size", 0)),
            "tie_word_embeddings": bool(getattr(config, "tie_word_embeddings", False)),
            "mlp_hidden_act": str(getattr(config, "mlp_hidden_act", "")),
        },
        "layout_sha256": layout.layout_sha256,
        "index_sha256": index_sha256,
        "shards": sorted((_shard_identity(model_dir, s) for s in shards), key=lambda item: item["name"]),
    }


def cache_entry_dir(fingerprint: dict[str, Any], cache_root: Path | None = None) -> Path:
    root = default_cache_root() if cache_root is None else Path(cache_root)
    return root / hashlib.sha256(_canonical_json(fingerprint)).hexdigest()[:32]


def _resolve_nested(root: nn.Module, key: str) -> tuple[nn.Module, str]:
    parent: Any = root
    parts = key.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _capture_placeholder(root: nn.Module, key: str) -> tuple[nn.Module, str, bool, Any]:
    parent, attr = _resolve_nested(root, key)
    if attr in parent._parameters:
        return parent, attr, True, parent._parameters[attr]
    if attr in parent._buffers:
        return parent, attr, False, parent._buffers[attr]
    raise KeyError(f"Key not found on model: {key}")


def _restore_placeholders(saved: list[tuple[nn.Module, str, bool, Any]]) -> None:
    for parent, attr, is_param, orig in reversed(saved):
        if is_param:
            parent._parameters[attr] = orig
        else:
            parent._buffers[attr] = orig


def _validate_cache_entry(
    entry_dir: Path,
    fingerprint: dict[str, Any],
    layout: ExpectedLayout,
) -> list[tuple[Path, dict[str, str]]]:
    _reject_symlink(entry_dir, "cache entry dir")
    if not entry_dir.is_dir():
        raise FileNotFoundError(entry_dir)
    manifest_path = entry_dir / "manifest.json"
    _reject_symlink(manifest_path, "cache manifest")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    msize = int(manifest_path.stat().st_size)
    if msize <= 0 or msize > _MAX_MANIFEST_BYTES:
        raise ValueError(f"Manifest size out of bounds: {msize}")

    manifest = json.loads(manifest_path.read_bytes().decode("utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be an object")
    if (
        manifest.get("format") != CACHE_FORMAT
        or type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") != CACHE_SCHEMA_VERSION
    ):
        raise ValueError("Manifest format/schema_version mismatch")
    if manifest.get("fingerprint") != fingerprint:
        raise ValueError("Manifest fingerprint mismatch")

    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("Manifest files list must be non-empty")

    resolved_entry = entry_dir.resolve()
    shard_plans: list[tuple[Path, dict[str, str]]] = []
    seen_files: set[str] = set()
    seen_dense: set[str] = set()
    seen_experts: set[str] = set()

    for item in raw_files:
        if not isinstance(item, dict):
            raise ValueError("Manifest file record must be an object")
        fname = item.get("name")
        fsize = item.get("size")
        raw_digests = item.get("tensors")
        if not isinstance(fname, str) or not _SHARD_NAME_RE.fullmatch(fname) or fname in seen_files:
            raise ValueError(f"Invalid or duplicate shard name: {fname!r}")
        if type(fsize) is not int or fsize <= 8:
            raise ValueError(f"Invalid shard size for {fname}: {fsize!r}")
        if not isinstance(raw_digests, dict) or not raw_digests:
            raise ValueError(f"Missing tensor checksums for {fname}")
        digests: dict[str, str] = {}
        for k, v in raw_digests.items():
            if not isinstance(k, str) or not isinstance(v, str) or not _SHA256_HEX_RE.fullmatch(v):
                raise ValueError(f"Invalid tensor checksum entry in {fname}: {k!r}")
            digests[k] = v
        seen_files.add(fname)

        spath = entry_dir / fname
        _reject_symlink(spath, f"cache shard {fname}")
        if spath.resolve().parent != resolved_entry or not spath.is_file():
            raise ValueError(f"Invalid cache shard path: {spath}")
        if int(spath.stat().st_size) != fsize:
            raise ValueError(f"Shard size mismatch for {fname}")

        with safe_open(str(spath), framework="pt", device="cpu") as fh:
            shard_keys = list(fh.keys())
            if set(shard_keys) != set(digests):
                raise ValueError(f"Tensor checksum map mismatch for {fname}")
            for key in shard_keys:
                sl = fh.get_slice(key)
                shape = tuple(int(d) for d in sl.get_shape())
                dtype_code = str(sl.get_dtype())
                del sl
                if key in layout.experts:
                    if key in seen_experts:
                        raise ValueError(f"Duplicate expert key in cache: {key}")
                    _, _, exp_dt, exp_shape = layout.experts[key]
                    if dtype_code != exp_dt or shape != exp_shape:
                        raise ValueError(f"Expert tensor mismatch for {key}: ({dtype_code}, {shape})")
                    seen_experts.add(key)
                elif key in layout.dense:
                    if key in seen_dense:
                        raise ValueError(f"Duplicate dense key in cache: {key}")
                    exp_dt, exp_shape = layout.dense[key]
                    if dtype_code != exp_dt or shape != exp_shape:
                        raise ValueError(f"Dense tensor mismatch for {key}: ({dtype_code}, {shape})")
                    seen_dense.add(key)
                else:
                    raise ValueError(f"Unexpected tensor key in cache: {key!r}")
        shard_plans.append((spath, digests))

    if not layout.required_dense.issubset(seen_dense):
        raise ValueError(f"Cache missing required dense keys: {sorted(layout.required_dense - seen_dense)[:5]}")
    if seen_experts != set(layout.experts):
        raise ValueError(f"Cache missing expert buffers: {sorted(set(layout.experts) - seen_experts)[:5]}")
    return shard_plans


def try_load_int4_cache(
    model: nn.Module,
    experts_by_layer: dict[int, nn.Module],
    loaded_slots: dict[int, set[tuple[int, str]]],
    model_dir: Path,
    shards: list[Path],
    config: Any,
    group_size: int,
    target_dev: torch.device,
    fp32_strict_suffixes: tuple[str, ...],
    set_nested_tensor: Callable[[nn.Module, str, torch.Tensor, torch.device], None],
    *,
    layout: ExpectedLayout | None = None,
    fingerprint: dict[str, Any] | None = None,
    cache_root: Path | None = None,
) -> bool:
    if not is_int4_cache_enabled():
        return False

    saved_placeholders: list[tuple[nn.Module, str, bool, Any]] = []
    try:
        root = default_cache_root() if cache_root is None else Path(cache_root)
        if not root.exists():
            return False
        _reject_symlink(root, "cache root")

        eff_layout = layout or build_expected_layout(model, experts_by_layer, config, fp32_strict_suffixes)
        eff_fp = fingerprint or build_cache_fingerprint(
            model_dir, shards, config, group_size, eff_layout, fp32_strict_suffixes
        )
        entry_dir = cache_entry_dir(eff_fp, cache_root=root)
        if not entry_dir.exists():
            return False

        # Validate every shard header, dtype, shape, checksum map, and full coverage before mutating the model.
        shard_plans = _validate_cache_entry(entry_dir, eff_fp, eff_layout)

        for spath, digests in shard_plans:
            with safe_open(str(spath), framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    tensor = fh.get_tensor(key)
                    if _tensor_sha256(tensor) != digests[key]:
                        raise ValueError(f"Cache payload checksum mismatch for {key} in {spath.name}")
                    if key in eff_layout.experts:
                        layer_idx, attr, _, _ = eff_layout.experts[key]
                        getattr(experts_by_layer[layer_idx], attr).copy_(tensor)
                    else:
                        saved_placeholders.append(_capture_placeholder(model, key))
                        set_nested_tensor(model, key, tensor, target_dev)
                    del tensor

        num_e = int(config.n_routed_experts)
        for layer_idx in experts_by_layer:
            for e_idx in range(num_e):
                loaded_slots[layer_idx].add((e_idx, "up_proj"))
                loaded_slots[layer_idx].add((e_idx, "down_proj"))

        if target_dev.type == "cuda":
            torch.cuda.synchronize(target_dev)
        print(f"[compact-moe] fast-loaded prequantized INT4 cache from {entry_dir}", flush=True)
        return True
    except Exception as exc:
        if saved_placeholders:
            _restore_placeholders(saved_placeholders)
        for slots in loaded_slots.values():
            slots.clear()
        print(f"[compact-moe] INT4 cache load skipped ({exc}); falling back to shard streaming", flush=True)
        return False


def _cpu_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    t = tensor.detach()
    return t if (t.device.type == "cpu" and t.is_contiguous()) else t.to(device="cpu").contiguous()


def try_save_int4_cache(
    model: nn.Module,
    experts_by_layer: dict[int, nn.Module],
    non_expert_keys: list[str],
    model_dir: Path,
    shards: list[Path],
    config: Any,
    group_size: int,
    fp32_strict_suffixes: tuple[str, ...],
    *,
    layout: ExpectedLayout | None = None,
    expected_fingerprint: dict[str, Any] | None = None,
    cache_root: Path | None = None,
    min_free_reserve_bytes: int | None = None,
) -> Path | None:
    if not is_int4_cache_enabled():
        return None

    stage_dir: Path | None = None
    try:
        root = default_cache_root() if cache_root is None else Path(cache_root)
        if root.exists():
            _reject_symlink(root, "cache root")
        else:
            root.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                with contextlib.suppress(OSError):
                    os.chmod(root, 0o700)

        eff_layout = layout or build_expected_layout(model, experts_by_layer, config, fp32_strict_suffixes)
        unique_dense = sorted(dict.fromkeys(non_expert_keys))
        for key in unique_dense:
            if key not in eff_layout.dense:
                raise ValueError(f"Unexpected dense key during cache save: {key!r}")
        required = eff_layout.required_dense or (frozenset(eff_layout.dense) - eff_layout.optional_dense)
        if not required.issubset(unique_dense):
            raise ValueError(f"Missing required dense keys during cache save: {sorted(required - set(unique_dense))[:5]}")

        fp = build_cache_fingerprint(model_dir, shards, config, group_size, eff_layout, fp32_strict_suffixes)
        if expected_fingerprint is not None and fp != expected_fingerprint:
            raise ValueError("Source shards changed during streaming load")

        entry_dir = cache_entry_dir(fp, cache_root=root)
        _reject_symlink(entry_dir, "cache entry dir")
        if entry_dir.exists():
            return entry_dir

        payload_bytes = sum(_nbytes(*eff_layout.dense[k]) for k in unique_dense) + sum(
            _nbytes(dt, sh) for _, _, dt, sh in eff_layout.experts.values()
        )
        reserve = (
            max(0, int(min_free_reserve_bytes))
            if min_free_reserve_bytes is not None
            else min(2 * 1024**3, max(16 * 1024**2, payload_bytes // 4))
        )
        if int(shutil.disk_usage(root).free) < payload_bytes + reserve:
            print(f"[compact-moe] INT4 cache save skipped: insufficient free space in {root}", flush=True)
            return None

        stage_dir = root / f".staging.{entry_dir.name}.{os.getpid()}.{secrets.token_hex(6)}"
        stage_dir.mkdir(mode=0o700, parents=False, exist_ok=False)

        files: list[dict[str, Any]] = []
        dense_batch: dict[str, torch.Tensor] = {}
        dense_batch_bytes = 0
        dense_idx = 0

        def _flush_dense() -> None:
            nonlocal dense_batch, dense_batch_bytes, dense_idx
            if not dense_batch:
                return
            fname = f"dense_{dense_idx:04d}.safetensors"
            out_path = stage_dir / fname
            digests = {k: _tensor_sha256(t) for k, t in dense_batch.items()}
            save_file(dense_batch, str(out_path), metadata={"format": CACHE_FORMAT})
            files.append({"name": fname, "size": int(out_path.stat().st_size), "tensors": digests})
            dense_batch = {}
            dense_batch_bytes = 0
            dense_idx += 1

        for key in unique_dense:
            exp_dt, exp_shape = eff_layout.dense[key]
            parent, attr = _resolve_nested(model, key)
            tensor = _cpu_contiguous(getattr(parent, attr))
            if tensor.dtype != _CODE_TO_DTYPE[exp_dt] or tuple(int(d) for d in tensor.shape) != exp_shape:
                raise ValueError(f"Dense tensor spec mismatch for {key}")
            t_bytes = _nbytes(exp_dt, exp_shape)
            if dense_batch and dense_batch_bytes + t_bytes > _DENSE_SHARD_LIMIT_BYTES:
                _flush_dense()
            dense_batch[key] = tensor
            dense_batch_bytes += t_bytes
        _flush_dense()

        for layer_idx in sorted(experts_by_layer):
            mod = experts_by_layer[layer_idx]
            layer_tensors: dict[str, torch.Tensor] = {}
            layer_digests: dict[str, str] = {}
            for attr in EXPERT_ATTRS:
                key = f"model.layers.{layer_idx}.mixer.experts.{attr}"
                _, _, exp_dt, exp_shape = eff_layout.experts[key]
                tensor = _cpu_contiguous(getattr(mod, attr))
                if tensor.dtype != _CODE_TO_DTYPE[exp_dt] or tuple(int(d) for d in tensor.shape) != exp_shape:
                    raise ValueError(f"Expert buffer spec mismatch for {key}")
                layer_tensors[key] = tensor
                layer_digests[key] = _tensor_sha256(tensor)
            fname = f"expert_L{layer_idx}.safetensors"
            out_path = stage_dir / fname
            save_file(layer_tensors, str(out_path), metadata={"format": CACHE_FORMAT})
            files.append({"name": fname, "size": int(out_path.stat().st_size), "tensors": layer_digests})
            del layer_tensors

        manifest = {
            "format": CACHE_FORMAT,
            "schema_version": CACHE_SCHEMA_VERSION,
            "fingerprint": fp,
            "files": files,
        }
        manifest_path = stage_dir / "manifest.json"
        with manifest_path.open("wb") as mfh:
            mfh.write(json.dumps(manifest, indent=2, allow_nan=False).encode("utf-8"))
            mfh.flush()
            os.fsync(mfh.fileno())

        # Publish the complete immutable entry directory in a single atomic rename.
        try:
            os.rename(stage_dir, entry_dir)
            stage_dir = None
        except OSError:
            if entry_dir.is_dir():
                return entry_dir
            raise

        total_bytes = sum(int(f["size"]) for f in files)
        print(f"[compact-moe] saved fast INT4 cache ({total_bytes / (1024**3):.2f} GiB) -> {entry_dir}", flush=True)
        return entry_dir
    except Exception as exc:
        print(f"[compact-moe] INT4 cache save skipped: {exc}", flush=True)
        return None
    finally:
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
