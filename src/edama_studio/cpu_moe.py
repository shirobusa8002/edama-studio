"""Runs MoE layers whose experts stay in system RAM.

Small batches (decoding, short prompts) are computed on the CPU next to the weights, routing included. Large batches
send the active experts to the GPU instead, because one transfer then serves hundreds of tokens.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from edama_ft.compact_moe import dequantize_int4_per_group
from edama_ft.routed_experts import QuantizedExperts
from edama_ft.ternary_moe import TernaryNemotronHExperts, dequantize_ternary_q2
from edama_ft.w4a8_moe import W4A8NemotronHExperts
from edama_studio.cuda_moe import gpu_moe_max_tokens, is_gpu_moe_cuda_enabled, load_native_cuda_moe

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parents[1]
_PKG_CSRC_PATH = _PKG_DIR / "csrc" / "edama_cpu_moe.cpp"
_CSRC_PATH = _PKG_CSRC_PATH if _PKG_CSRC_PATH.is_file() else (_REPO_ROOT / "csrc" / "edama_cpu_moe.cpp")
_PREBUILT_DIR = _PKG_DIR / "prebuilt"
_RUST_DIR = _REPO_ROOT / "rust_cpu_moe"
_CACHE_DIR = Path.home() / ".cache" / "edama-studio"

_DEFAULT_CPU_TOKENS = 64
_MAX_NATIVE_GROUPS = 128
_MAX_NATIVE_TOP_K = 32

_LOAD_LOCK = threading.Lock()
_CACHED_KERNEL: NativeCpuMoeKernel | None | bool = False
_AUTO_KERNEL = object()


@dataclass(frozen=True)
class NativeCpuMoeKernel:
    lib: ctypes.CDLL
    path: Path
    backend_name: str
    flags: int
    source_kind: str

    @property
    def has_openmp_or_pool(self) -> bool:
        return bool(self.flags & 1)

    @property
    def has_avx2_fma(self) -> bool:
        return bool(self.flags & 2)


def _bind_symbols(lib: ctypes.CDLL) -> tuple[str, int]:
    lib.edama_cpu_moe_backend_info.argtypes = []
    lib.edama_cpu_moe_backend_info.restype = ctypes.c_int32
    ptr, i32, f32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_float
    lib.edama_cpu_moe_route_f32.argtypes = [ptr] * 3 + [i32] * 5 + [f32, ptr, ptr, i32]
    lib.edama_cpu_moe_route_f32.restype = None
    lib.edama_cpu_moe_ternary_f32.argtypes = [ptr] * 8 + [i32] * 7
    lib.edama_cpu_moe_ternary_f32.restype = None
    lib.edama_cpu_moe_int4_f32.argtypes = [ptr] * 8 + [i32] * 8
    lib.edama_cpu_moe_int4_f32.restype = None

    flags = int(lib.edama_cpu_moe_backend_info())
    tags = ["rust-cdylib" if flags & 4 else "cpp17"]
    if flags & 2:
        tags.append("avx2+fma")
    if flags & 1:
        tags.append("multithread")
    return "+".join(tags), flags


def _lib_ext() -> str:
    return {"windows": ".dll", "darwin": ".dylib"}.get(platform.system().lower(), ".so")


def _cpu_fingerprint() -> bytes:
    # Libraries built with -march=native only run on CPUs with the same feature set.
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines()
        return next((line for line in lines if line.startswith("flags")), "").encode("utf-8")
    except OSError:
        return platform.processor().encode("utf-8")


def _short_hash(*parts: bytes) -> str:
    return hashlib.sha256(b"".join(parts)).hexdigest()[:12]


def _build_cpp_kernel() -> tuple[Path, str] | None:
    if not _CSRC_PATH.is_file():
        return None
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _CACHE_DIR / f"edama_cpu_moe_cpp_{_short_hash(_CSRC_PATH.read_bytes(), _cpu_fingerprint())}{_lib_ext()}"
    if out_path.is_file():
        return out_path, "cpp"

    # Compile beside the target and rename, so a parallel process never loads a half-written library.
    tmp_path = out_path.with_name(f"{out_path.stem}.{os.getpid()}{_lib_ext()}")
    is_windows = platform.system().lower() == "windows"
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is not None:
        base_cmd = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC", str(_CSRC_PATH), "-o", str(tmp_path)]
        if not is_windows:
            base_cmd.append("-pthread")
        native = ["-march=native"] if platform.machine().lower() in ("x86_64", "amd64") else []
        commands = [[*base_cmd, *native], base_cmd] if native else [base_cmd]
    elif is_windows and shutil.which("cl") is not None:
        commands = [
            [shutil.which("cl"), "/nologo", "/O2", "/std:c++17", "/arch:AVX2", "/EHsc", "/LD", str(_CSRC_PATH), f"/Fe:{tmp_path}"]
        ]
    else:
        return None
    for cmd in commands:
        if subprocess.run(cmd, capture_output=True, text=True).returncode == 0 and tmp_path.is_file():
            os.replace(tmp_path, out_path)
            return out_path, "cpp"
    return None


def _rust_source_hash() -> str | None:
    sources = [_RUST_DIR / "Cargo.toml", *sorted((_RUST_DIR / "src").glob("*.rs"))]
    if len(sources) < 2 or not all(path.is_file() for path in sources):
        return None
    return _short_hash(*(path.read_bytes().replace(b"\r\n", b"\n") for path in sources))


def _load_prebuilt_windows_kernel() -> tuple[Path, str] | None:
    if platform.system().lower() != "windows" or platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    dll_path = _PREBUILT_DIR / "edama_cpu_moe_win_amd64.dll"
    if not dll_path.is_file():
        return None
    sha_path = _PREBUILT_DIR / "edama_cpu_moe_win_amd64.sha256"
    source_hash = _rust_source_hash()
    if source_hash is not None and shutil.which("cargo") is not None and sha_path.is_file():
        if sha_path.read_text(encoding="utf-8").strip() != source_hash:
            return None
    return dll_path, "rust-prebuilt"


def _load_prebuilt_macos_kernel() -> tuple[Path, str] | None:
    if platform.system().lower() != "darwin" or platform.machine().lower() != "arm64":
        return None
    dylib = _PREBUILT_DIR / "edama_cpu_moe_macos_arm64.dylib"
    return (dylib, "cpp-prebuilt") if dylib.is_file() else None


def _build_rust_kernel() -> tuple[Path, str] | None:
    source_hash = _rust_source_hash()
    cargo = shutil.which("cargo")
    if source_hash is None or cargo is None:
        return None
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ext = _lib_ext()
    out_path = _CACHE_DIR / f"edama_cpu_moe_rs_{source_hash}{ext}"
    if out_path.is_file():
        return out_path, "rust"

    for extra in (["--offline"], []):
        res = subprocess.run([cargo, "build", "--release", *extra], cwd=str(_RUST_DIR), capture_output=True, text=True)
        if res.returncode == 0:
            break
    else:
        return None

    for name in (f"edama_cpu_moe{ext}", f"libedama_cpu_moe{ext}"):
        built = _RUST_DIR / "target" / "release" / name
        if built.is_file():
            shutil.copy2(built, out_path)
            return out_path, "rust"
    return None


def load_native_cpu_moe(force_rebuild: bool = False) -> NativeCpuMoeKernel | None:
    global _CACHED_KERNEL
    with _LOAD_LOCK:
        if not force_rebuild and _CACHED_KERNEL is not False:
            return _CACHED_KERNEL if isinstance(_CACHED_KERNEL, NativeCpuMoeKernel) else None

        prefer = os.environ.get("EDAMA_CPU_MOE_BACKEND", "auto").strip().lower()
        if prefer == "pytorch":
            _CACHED_KERNEL = None
            return None

        builders = [_load_prebuilt_macos_kernel, _build_cpp_kernel, _load_prebuilt_windows_kernel, _build_rust_kernel]
        if prefer == "rust":
            builders = [_load_prebuilt_windows_kernel, _build_rust_kernel, _build_cpp_kernel]
        for builder in builders:
            try:
                built = builder()
                if built is None:
                    continue
                lib_path, source_kind = built
                lib = ctypes.CDLL(str(lib_path))
                backend_name, flags = _bind_symbols(lib)
            except (OSError, AttributeError, subprocess.SubprocessError):
                continue
            if flags & 4 and not flags & 2:  # the Rust kernel has no path for CPUs without AVX2
                continue
            _CACHED_KERNEL = NativeCpuMoeKernel(lib, lib_path, backend_name, flags, source_kind)
            return _CACHED_KERNEL

        print(
            "[cpu-moe] no native compiler found (g++/clang++/cargo); using PyTorch fallback. "
            "Install build-essential python3-dev on Ubuntu/WSL2 or Rust on Windows for native SIMD speed.",
            flush=True,
        )
        _CACHED_KERNEL = None
        return None


def _native_shape_ok(k_dim: int, m_dim: int, up_scales: torch.Tensor, down_scales: torch.Tensor) -> bool:
    return (
        k_dim % 64 == 0
        and m_dim % 64 == 0
        and max(k_dim, m_dim) <= 64 * _MAX_NATIVE_GROUPS
        and up_scales.shape[-1] == k_dim // 64
        and down_scales.shape[-1] == m_dim // 64
    )


def _pytorch_cpu_fallback(
    x_cpu: torch.Tensor,
    top_k_idx_cpu: torch.Tensor,
    top_k_w_cpu: torch.Tensor,
    up: torch.Tensor,
    up_scales: torch.Tensor,
    down: torch.Tensor,
    down_scales: torch.Tensor,
    act_fn,
    dequantize,
    is_w4a8: bool = False,
) -> torch.Tensor:
    def _fake_int8(v: torch.Tensor) -> torch.Tensor:
        if not is_w4a8:
            return v
        step = (v.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
        return torch.round(v / step).clamp(-127.0, 127.0) * step

    cpu = torch.device("cpu")
    out = torch.zeros_like(x_cpu, dtype=torch.float32)
    for e_idx in (int(e) for e in torch.unique(top_k_idx_cpu).tolist() if 0 <= int(e) < up.shape[0]):
        pos_tok, pos_k = torch.where(top_k_idx_cpu == e_idx)
        x_e = _fake_int8(x_cpu[pos_tok].float())
        h = _fake_int8(act_fn(F.linear(x_e, dequantize(up[e_idx], up_scales[e_idx], cpu, torch.float32))))
        y = F.linear(h, dequantize(down[e_idx], down_scales[e_idx], cpu, torch.float32))
        out.index_add_(0, pos_tok, y * top_k_w_cpu[pos_tok, pos_k, None].float())
    return out


def _cpu_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    matrices: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    is_ternary: bool,
    is_w4a8: bool,
    is_relu2: bool,
    act_fn,
    num_threads: int | None,
    kernel: NativeCpuMoeKernel | None,
) -> torch.Tensor:
    tokens, k_dim = hidden_states.shape
    if tokens == 0 or top_k_index.shape[1] == 0:
        return torch.zeros_like(hidden_states)
    up, up_scales, down, down_scales = matrices
    e_dim, m_dim = int(up.shape[0]), int(up.shape[1])
    x = hidden_states.detach().to(device="cpu", dtype=torch.float32).contiguous()
    idx = top_k_index.detach().to(device="cpu", dtype=torch.int32).contiguous()
    w = top_k_weights.detach().to(device="cpu", dtype=torch.float32).contiguous()

    if kernel is not None and _native_shape_ok(k_dim, m_dim, up_scales, down_scales):
        out = torch.empty_like(x)
        ptrs = [t.data_ptr() for t in (x, idx, w, up, up_scales, down, down_scales, out)]
        dims = (tokens, k_dim, m_dim, e_dim, int(idx.shape[1]), int(is_relu2))
        if is_ternary:
            kernel.lib.edama_cpu_moe_ternary_f32(*ptrs, *dims, int(num_threads or 0))
        else:
            kernel.lib.edama_cpu_moe_int4_f32(*ptrs, *dims, int(is_w4a8), int(num_threads or 0))
    else:
        dequantize = dequantize_ternary_q2 if is_ternary else dequantize_int4_per_group
        out = _pytorch_cpu_fallback(x, idx.long(), w, *matrices, act_fn, dequantize, is_w4a8)
    return out.to(device=hidden_states.device, dtype=hidden_states.dtype)


def cpu_moe_ternary_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_q2: torch.Tensor,
    up_scales: torch.Tensor,
    down_q2: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    act_fn,
    num_threads: int | None = None,
    kernel: NativeCpuMoeKernel | None | object = _AUTO_KERNEL,
) -> torch.Tensor:
    return _cpu_forward(
        hidden_states, top_k_index, top_k_weights, (up_q2, up_scales, down_q2, down_scales),
        is_ternary=True, is_w4a8=False, is_relu2=is_relu2, act_fn=act_fn, num_threads=num_threads,
        kernel=load_native_cpu_moe() if kernel is _AUTO_KERNEL else kernel,
    )


def cpu_moe_int4_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    is_w4a8: bool,
    act_fn,
    num_threads: int | None = None,
    kernel: NativeCpuMoeKernel | None | object = _AUTO_KERNEL,
) -> torch.Tensor:
    return _cpu_forward(
        hidden_states, top_k_index, top_k_weights, (up_packed, up_scales, down_packed, down_scales),
        is_ternary=False, is_w4a8=is_w4a8, is_relu2=is_relu2, act_fn=act_fn, num_threads=num_threads,
        kernel=load_native_cpu_moe() if kernel is _AUTO_KERNEL else kernel,
    )


class _HostBuffers:
    """Pinned host buffers for one activation batch, reused by every offloaded layer."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.event = torch.cuda.Event()
        self._shape = (0, 0, 0)
        self._bufs: tuple[torch.Tensor, ...] = ()

    def views(self, tokens: int, hidden: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if tokens > self._shape[0] or (hidden, top_k) != self._shape[1:]:
            rows = max(tokens, self._shape[0])
            self._shape = (rows, hidden, top_k)
            self._bufs = tuple(
                torch.empty((rows, cols), dtype=dtype, pin_memory=True)
                for cols, dtype in (
                    (hidden, torch.float32), (top_k, torch.int32), (top_k, torch.float32), (hidden, torch.float32)
                )
            )
        x, idx, w, out = (buf[:tokens] for buf in self._bufs)
        return x, idx, w, out


@dataclass
class _HybridPlan:
    kernel: NativeCpuMoeKernel | None
    num_threads: int | None
    max_cpu_tokens: int
    host: _HostBuffers | None


class _OffloadedLayer:
    """Replaces the forward passes of one MoE layer whose experts are in system RAM."""

    def __init__(self, experts: QuantizedExperts, plan: _HybridPlan) -> None:
        self.experts = experts
        self.plan = plan
        self.experts_forward_orig = experts.forward
        self.is_ternary = isinstance(experts, TernaryNemotronHExperts)
        self.is_w4a8 = isinstance(experts, W4A8NemotronHExperts)
        up, up_scales, down, down_scales = experts.matrices()
        self.native_ok = plan.kernel is not None and _native_shape_ok(
            int(down.shape[1]), int(up.shape[1]), up_scales, down_scales
        )
        self.mixer: nn.Module | None = None

    def _prefers_cpu(self, tokens: int) -> bool:
        return self.native_ok and tokens <= self.plan.max_cpu_tokens

    def _trains(self, hidden_states: torch.Tensor) -> bool:
        """The CPU path has no gradients, and it cannot read scales that are being trained as FP32 parameters."""
        return (torch.is_grad_enabled() and hidden_states.requires_grad) or self.experts.matrices()[1].requires_grad

    def experts_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        args = (hidden_states, top_k_index, top_k_weights)
        if self._trains(hidden_states):
            return self.experts_forward_orig(*args)
        if hidden_states.device.type == "cuda" and not self._prefers_cpu(int(hidden_states.shape[0])):
            return self.experts_forward_orig(*args)
        return _cpu_forward(
            *args, self.experts.matrices(),
            is_ternary=self.is_ternary, is_w4a8=self.is_w4a8, is_relu2=self.experts._is_relu2, act_fn=self.experts.act_fn,
            num_threads=self.plan.num_threads, kernel=self.plan.kernel if self.native_ok else None,
        )

    def bind_mixer(self, mixer: nn.Module) -> bool:
        """Also route on the CPU when the router is the plain single-group kind."""
        gate = getattr(mixer, "gate", None)
        if (
            not self.native_ok
            or self.plan.host is None
            or not isinstance(getattr(mixer, "shared_experts", None), nn.Module)
            or getattr(gate, "num_group", 0) != 1
            or not 0 < int(getattr(gate, "top_k", 0)) <= _MAX_NATIVE_TOP_K
            or not isinstance(getattr(mixer, "fc1_latent_proj", None), nn.Identity)
            or not isinstance(getattr(mixer, "fc2_latent_proj", None), nn.Identity)
        ):
            return False
        self.mixer = mixer
        self.mixer_forward_orig = mixer.forward
        self.gate_weight = gate.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
        self.gate_bias = gate.e_score_correction_bias.detach().to(device="cpu", dtype=torch.float32).contiguous()
        self.top_k = int(gate.top_k)
        self.route_args = (int(bool(gate.norm_topk_prob)), float(gate.routed_scaling_factor))
        return True

    def mixer_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        k_dim = int(hidden_states.shape[-1])
        tokens = hidden_states.numel() // k_dim
        if (
            hidden_states.device.type != "cuda"
            or tokens == 0
            or self._trains(hidden_states)
            or not self._prefers_cpu(tokens)
        ):
            return self.mixer_forward_orig(hidden_states)

        host, lib, threads = self.plan.host, self.plan.kernel.lib, int(self.plan.num_threads or 0)
        up, up_scales, down, down_scales = self.experts.matrices()
        e_dim, m_dim = int(up.shape[0]), int(up.shape[1])
        with host.lock:
            x, idx, w, out = host.views(tokens, k_dim, self.top_k)
            x.copy_(hidden_states.reshape(tokens, k_dim), non_blocking=True)
            host.event.record()
            shared = self.mixer.shared_experts(hidden_states)
            host.event.synchronize()
            lib.edama_cpu_moe_route_f32(
                x.data_ptr(), self.gate_weight.data_ptr(), self.gate_bias.data_ptr(),
                tokens, k_dim, e_dim, self.top_k, *self.route_args, idx.data_ptr(), w.data_ptr(), threads,
            )
            ptrs = [t.data_ptr() for t in (x, idx, w, up, up_scales, down, down_scales, out)]
            dims = (tokens, k_dim, m_dim, e_dim, self.top_k, int(self.experts._is_relu2))
            if self.is_ternary:
                lib.edama_cpu_moe_ternary_f32(*ptrs, *dims, threads)
            else:
                lib.edama_cpu_moe_int4_f32(*ptrs, *dims, int(self.is_w4a8), threads)
            # The next writer of `out` first waits for a copy queued behind this one, so it cannot overtake the upload.
            routed = torch.empty_like(hidden_states).copy_(out.view(hidden_states.shape), non_blocking=True)
        return routed + shared


def _measure_cpu_token_limit(layer: _OffloadedLayer, device: torch.device) -> int:
    """Largest batch for which the CPU beats sending the active experts to the GPU on this machine."""
    up, _, down, _ = layer.experts.matrices()
    n_experts, k_dim = int(up.shape[0]), int(down.shape[1])
    top_k = min(6, n_experts)

    def _seconds(tokens: int, on_cpu: bool) -> float:
        layer.plan.max_cpu_tokens = tokens if on_cpu else 0
        hidden = torch.randn((tokens, k_dim), device=device, dtype=torch.bfloat16)
        idx = torch.rand((tokens, n_experts), device=device).topk(top_k, dim=-1).indices
        weights = torch.full((tokens, top_k), 1.0 / top_k, device=device, dtype=torch.bfloat16)
        times = []
        for _ in range(4):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            if layer.mixer is not None:
                layer.mixer_forward(hidden.unsqueeze(0))
            else:
                layer.experts_forward(hidden, idx, weights)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - start)
        return min(times)

    probe = _DEFAULT_CPU_TOKENS
    with torch.no_grad():
        if _seconds(1, on_cpu=True) > _seconds(1, on_cpu=False):
            return 0
        return max(16, min(512, int(probe * _seconds(probe, on_cpu=False) / _seconds(probe, on_cpu=True))))


def install_hybrid_cpu_moe_patches(
    model: nn.Module,
    num_threads: int | None = None,
    max_cpu_batch_tokens: int | None = None,
    max_cuda_batch_tokens: int | None = None,
) -> dict[str, Any]:
    """Patch every MoE layer whose experts are in system RAM. `max_cpu_batch_tokens=None` measures the best split."""
    remove_hybrid_cpu_moe_patches(model)
    kernel = load_native_cpu_moe()
    model_device = next((t.device for t in (*model.parameters(), *model.buffers())), torch.device("cpu"))
    on_gpu = model_device.type == "cuda"
    cuda_kernel = load_native_cuda_moe() if (on_gpu and is_gpu_moe_cuda_enabled()) else None
    eff_cuda_tokens = gpu_moe_max_tokens(max_cuda_batch_tokens)
    plan = _HybridPlan(
        kernel=kernel,
        num_threads=num_threads,
        max_cpu_tokens=_DEFAULT_CPU_TOKENS if max_cpu_batch_tokens is None else int(max_cpu_batch_tokens),
        host=_HostBuffers() if on_gpu else None,
    )
    residency_on_cpu = ("cpu_simd" if kernel.has_avx2_fma else "cpu_native") if kernel is not None else ("cpu_pinned_gpu_bmm" if on_gpu else "cpu_pytorch")
    layers: list[_OffloadedLayer] = []
    gpu_modules: list[QuantizedExperts] = []
    gpu_layers = 0
    patched_gpu_layers = 0
    layer_residency: dict[str, str] = {}
    parents = {id(child): module for module in model.modules() for child in module.children()}
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, QuantizedExperts):
            continue
        if mod.matrices()[0].device.type != "cpu":
            gpu_layers += 1
            layer_residency[name] = "gpu"
            if max_cuda_batch_tokens is not None:
                mod._edama_max_cuda_tokens = eff_cuda_tokens
                gpu_modules.append(mod)
            if cuda_kernel is not None and mod._cuda_moe_spec() is not None:
                patched_gpu_layers += 1
            continue
        layer_residency[name] = residency_on_cpu
        layer = _OffloadedLayer(mod, plan)
        mod.forward = layer.experts_forward
        mod._edama_hybrid_patched = True
        mixer = parents.get(id(mod))
        if mixer is not None and layer.bind_mixer(mixer):
            mixer.forward = layer.mixer_forward
        layers.append(layer)
    model._edama_hybrid_layers = layers
    model._edama_gpu_moe_modules = gpu_modules

    if max_cpu_batch_tokens is None and layers and layers[0].native_ok and on_gpu:
        plan.max_cpu_tokens = _measure_cpu_token_limit(layers[0], model_device)

    return {
        "backend": kernel.backend_name if kernel is not None else ("pytorch_gpu_bmm_fallback" if on_gpu else "pytorch_fallback"),
        "kernel_path": str(kernel.path) if kernel is not None else None,
        "gpu_backend": (f"cuda_fused_v{cuda_kernel.version}" if cuda_kernel is not None
                        else "mps_pytorch" if model_device.type == "mps" else "pytorch_fallback"),
        "gpu_kernel_path": str(cuda_kernel.path) if cuda_kernel is not None else None,
        "has_avx2_fma": bool(kernel is not None and kernel.has_avx2_fma),
        "has_multithread": bool(kernel is not None and kernel.has_openmp_or_pool),
        "max_cpu_batch_tokens": plan.max_cpu_tokens,
        "max_cuda_batch_tokens": eff_cuda_tokens,
        "gpu_moe_layers": gpu_layers,
        "patched_gpu_layers": patched_gpu_layers,
        "cpu_moe_layers": len(layers),
        "patched_cpu_layers": len(layers),
        "layer_residency": layer_residency,
    }


def remove_hybrid_cpu_moe_patches(model: nn.Module) -> None:
    for mod in model.__dict__.pop("_edama_gpu_moe_modules", ()):
        mod.__dict__.pop("_edama_max_cuda_tokens", None)
    for layer in model.__dict__.pop("_edama_hybrid_layers", ()):
        layer.experts.__dict__.pop("forward", None)
        layer.experts._edama_hybrid_patched = False
        if layer.mixer is not None:
            layer.mixer.__dict__.pop("forward", None)
