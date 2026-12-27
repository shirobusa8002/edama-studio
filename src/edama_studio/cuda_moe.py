from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import torch

_PKG_DIR = Path(__file__).resolve().parent
_CU_PATH = _PKG_DIR / "csrc" / "edama_cuda_moe.cu"
_CACHE_DIR = Path.home() / ".cache" / "edama-studio"

_DEFAULT_MAX_CUDA_MOE_TOKENS = 256
_ENABLE_VALUES = frozenset({"cuda", "1", "true", "yes", "on"})
_DISABLE_VALUES = frozenset({"pytorch", "0", "false", "no", "off", "disable", "disabled"})

_LOAD_LOCK = threading.Lock()
_CACHED_CUDA_KERNEL: NativeCudaMoeKernel | None | bool = False


@dataclass(frozen=True)
class NativeCudaMoeKernel:
    lib: ctypes.CDLL
    path: Path
    version: int


def is_gpu_moe_cuda_enabled() -> bool:
    """GPU fused CUDA MoE dispatch stays opt-in until explicitly requested via EDAMA_GPU_MOE_BACKEND=cuda."""
    return os.environ.get("EDAMA_GPU_MOE_BACKEND", "").strip().lower() in _ENABLE_VALUES


def _is_cuda_backend_disabled() -> bool:
    return os.environ.get("EDAMA_GPU_MOE_BACKEND", "").strip().lower() in _DISABLE_VALUES


def gpu_moe_max_tokens(override: int | None = None) -> int:
    if override is not None:
        return max(0, int(override))
    raw = os.environ.get("EDAMA_GPU_MOE_MAX_TOKENS", "").strip()
    if not raw:
        return _DEFAULT_MAX_CUDA_MOE_TOKENS
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_MAX_CUDA_MOE_TOKENS


def _lib_ext() -> str:
    return {"windows": ".dll", "darwin": ".dylib"}.get(platform.system().lower(), ".so")


@contextlib.contextmanager
def _cuda_device_guard(dev: torch.device):
    idx = dev.index
    if idx is not None and torch.cuda.current_device() != idx:
        with torch.cuda.device(dev):
            yield
    else:
        yield


def _find_nvcc_candidates() -> list[str]:
    is_win = platform.system().lower() == "windows"
    exe_name = "nvcc.exe" if is_win else "nvcc"
    candidates: list[str] = []

    env_nvcc = os.environ.get("EDAMA_NVCC", "").strip()
    if env_nvcc:
        candidates.append(env_nvcc)

    torch_cuda = getattr(torch.version, "cuda", None)
    if torch_cuda:
        if is_win:
            candidates.append(rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v{torch_cuda}\bin\nvcc.exe")
        else:
            candidates.append(f"/usr/local/cuda-{torch_cuda}/bin/nvcc")

    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        root = os.environ.get(env_key, "").strip()
        if root:
            candidates.append(str(Path(root) / "bin" / exe_name))

    on_path = shutil.which("nvcc")
    if on_path:
        candidates.append(on_path)

    if is_win:
        toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if toolkit_root.is_dir():
            for child in sorted(toolkit_root.glob("v*"), reverse=True):
                candidates.append(str(child / "bin" / "nvcc.exe"))
    else:
        candidates.append("/usr/local/cuda/bin/nvcc")
        usr_local = Path("/usr/local")
        if usr_local.is_dir():
            for child in sorted(usr_local.glob("cuda-*"), reverse=True):
                candidates.append(str(child / "bin" / "nvcc"))
        candidates.append("/usr/bin/nvcc")

    seen: set[str] = set()
    valid: list[str] = []
    for cand in candidates:
        p = Path(cand)
        if not p.is_file():
            continue
        key = os.path.normcase(str(p.resolve()))
        if key not in seen:
            seen.add(key)
            valid.append(str(p))
    return valid


def _find_vcvars64() -> str | None:
    if platform.system().lower() != "windows":
        return None
    prog_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    prog_x64 = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    for vswhere in (
        prog_x86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe",
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"),
    ):
        if not vswhere.is_file():
            continue
        try:
            res = subprocess.run(
                [
                    str(vswhere),
                    "-utf8",
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                capture_output=True,
                timeout=15,
            )
            if res.returncode == 0 and res.stdout:
                stdout_txt = res.stdout.decode("utf-8", errors="replace")
                for line in reversed(stdout_txt.splitlines()):
                    inst = line.strip()
                    if inst:
                        vc_bat = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                        if vc_bat.is_file():
                            return str(vc_bat)
        except (OSError, subprocess.SubprocessError):
            pass

    for root in (prog_x86, prog_x64):
        for year in ("2022", "2019"):
            for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
                cand = root / "Microsoft Visual Studio" / year / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return str(cand)
    return None


def _nvcc_fingerprint(nvcc: str) -> bytes:
    try:
        res = subprocess.run([nvcc, "--version"], capture_output=True, timeout=15)
        if res.returncode == 0 and res.stdout:
            txt = res.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
            return txt.encode("utf-8")
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        st = Path(nvcc).stat()
        return f"{nvcc}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8", errors="replace")
    except OSError:
        return nvcc.encode("utf-8", errors="replace")


def _target_cuda_archs() -> list[str]:
    env_archs = os.environ.get("EDAMA_CUDA_ARCHS", "").strip()
    if env_archs:
        parsed = [tok.strip().removeprefix("sm_") for tok in env_archs.split(",") if tok.strip()]
        if parsed and all(tok.isdigit() for tok in parsed):
            return sorted(set(parsed))
    dev_idx = torch.cuda.current_device() if torch.cuda.is_initialized() else 0
    maj, minor = torch.cuda.get_device_capability(dev_idx)
    return [f"{maj}{minor}"]


def _atomic_publish(tmp_out: Path, out_path: Path) -> bool:
    try:
        os.replace(tmp_out, out_path)
        return True
    except PermissionError:
        # On Windows a parallel process that already built and loaded out_path holds a file lock on the DLL.
        return out_path.is_file()
    except OSError:
        return out_path.is_file()


def _compile_with_nvcc(nvcc: str, archs: list[str], force_rebuild: bool) -> Path | None:
    is_win = platform.system().lower() == "windows"
    host_flags = ["/utf-8,/EHsc,/MD,/nologo"] if is_win else ["-fPIC"]
    base_flags = ["-O3", "-std=c++17", "-shared", "-Xcompiler", *host_flags]
    gencode_flags: list[str] = []
    for arch in archs:
        gencode_flags.extend(["-gencode", f"arch=compute_{arch},code=sm_{arch}"])

    try:
        src_bytes = _CU_PATH.read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        return None

    key_material = b"|".join(
        [
            b"edama_cuda_moe_v301",
            src_bytes,
            _nvcc_fingerprint(nvcc),
            " ".join([*base_flags, *gencode_flags]).encode("utf-8"),
            platform.system().lower().encode("utf-8"),
            platform.machine().lower().encode("utf-8"),
        ]
    )
    src_hash = hashlib.sha256(key_material).hexdigest()[:12]
    ext = _lib_ext()
    out_path = _CACHE_DIR / f"edama_cuda_moe_v301_{src_hash}{ext}"
    if out_path.is_file() and not force_rebuild:
        return out_path

    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp_dir = _CACHE_DIR / f".build_cuda_{src_hash}_{os.getpid()}_{threading.get_ident()}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return out_path if (out_path.is_file() and not force_rebuild) else None

    local_cu_name = "kernel.cu"
    local_out_name = f"kernel_out{ext}"
    tmp_cu = tmp_dir / local_cu_name
    tmp_out = tmp_dir / local_out_name
    vcvars = _find_vcvars64() if is_win else None
    cl_on_path = shutil.which("cl") is not None

    try:
        # Stage source as pure-ASCII kernel.cu inside tmp_dir so cmd.exe never interpolates non-ASCII repo paths.
        tmp_cu.write_bytes(src_bytes)
        all_flags = [*base_flags, *gencode_flags]
        if is_win and vcvars is not None and not cl_on_path:
            quoted = " ".join(
                f'"{arg}"' if (" " in arg or "/" in arg or "\\" in arg) else arg
                for arg in all_flags
            )
            bat_path = tmp_dir / "build.bat"
            bat_path.write_text(
                f'@echo off\r\n'
                f'call "{vcvars}" >nul 2>&1\r\n'
                f'if errorlevel 1 exit /b 1\r\n'
                f'"{nvcc}" {quoted} "{local_cu_name}" -o "{local_out_name}"\r\n',
                encoding="utf-8",
            )
            res = subprocess.run(
                ["cmd.exe", "/d", "/c", "build.bat"],
                cwd=str(tmp_dir),
                capture_output=True,
                timeout=240,
            )
        else:
            cmd = [nvcc, *all_flags, local_cu_name, "-o", local_out_name]
            res = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, timeout=240)
        if res.returncode == 0 and tmp_out.is_file() and _atomic_publish(tmp_out, out_path):
            return out_path
    except (OSError, subprocess.SubprocessError):
        return out_path if (out_path.is_file() and not force_rebuild) else None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return None


def _build_cuda_kernel(force_rebuild: bool = False) -> Path | None:
    if not torch.cuda.is_available() or not _CU_PATH.is_file():
        return None
    try:
        archs = _target_cuda_archs()
    except RuntimeError:
        return None
    for nvcc in _find_nvcc_candidates():
        built = _compile_with_nvcc(nvcc, archs, force_rebuild=force_rebuild)
        if built is not None:
            return built
    return None


def _bind_cuda_symbols(lib: ctypes.CDLL) -> int:
    lib.edama_cuda_moe_version.argtypes = []
    lib.edama_cuda_moe_version.restype = ctypes.c_int32

    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    f32 = ctypes.c_float

    lib.edama_cuda_moe_int4_forward.argtypes = [
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32,
        vp,
    ]
    lib.edama_cuda_moe_int4_forward.restype = i32

    lib.edama_cuda_moe_ternary_forward.argtypes = [
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        vp,
    ]
    lib.edama_cuda_moe_ternary_forward.restype = i32

    ver = int(lib.edama_cuda_moe_version())
    if ver >= 300:
        lib.edama_cuda_rmsnorm_bf16.argtypes = [vp, vp, vp, i32, i32, f32, vp]
        lib.edama_cuda_rmsnorm_bf16.restype = i32

        lib.edama_cuda_rmsnorm_gated_bf16.argtypes = [vp, vp, i32, vp, vp, i32, i32, i32, f32, vp]
        lib.edama_cuda_rmsnorm_gated_bf16.restype = i32

        lib.edama_cuda_moe_err_norm_mod_bf16.argtypes = [vp, vp, vp, vp, vp, vp, i32, i32, f32, f32, vp]
        lib.edama_cuda_moe_err_norm_mod_bf16.restype = i32

        lib.edama_cuda_moe_rec_epilogue_bf16.argtypes = [vp, vp, vp, vp, f32, vp, i32, vp]
        lib.edama_cuda_moe_rec_epilogue_bf16.restype = i32

        lib.edama_cuda_relu2_bf16.argtypes = [vp, vp, i32, vp]
        lib.edama_cuda_relu2_bf16.restype = i32

        lib.edama_cuda_rank_recurrent_bf16.argtypes = [
            vp, vp, i32, i32, i32, f32,
            vp, vp, vp, vp, vp, vp, vp, vp,
            vp,
        ]
        lib.edama_cuda_rank_recurrent_bf16.restype = i32

        lib.edama_cuda_topk_router.argtypes = [
            vp, i32, vp, vp, vp, vp, vp,
            i32, i32, i32, i32, i32, f32, vp,
        ]
        lib.edama_cuda_topk_router.restype = i32

        lib.edama_cuda_mamba2_step_bf16.argtypes = [
            vp, i32, vp, vp, vp, vp,
            vp, vp, vp, vp, vp, vp,
            vp, vp, vp,
            i32, i32, i32, i32, i32, i32, i32,
            f32, vp,
        ]
        lib.edama_cuda_mamba2_step_bf16.restype = i32

        lib.edama_cuda_gqa_decode_bf16.argtypes = [
            vp, vp, vp, vp, vp, vp, vp,
            i32, i32, i32, i32, i32, f32, i32, vp,
        ]
        lib.edama_cuda_gqa_decode_bf16.restype = i32

    return ver


def load_native_cuda_moe(force_rebuild: bool = False) -> NativeCudaMoeKernel | None:
    global _CACHED_CUDA_KERNEL
    if _is_cuda_backend_disabled():
        return None
    with _LOAD_LOCK:
        if _is_cuda_backend_disabled():
            return None
        if not force_rebuild and _CACHED_CUDA_KERNEL is not False:
            return _CACHED_CUDA_KERNEL if isinstance(_CACHED_CUDA_KERNEL, NativeCudaMoeKernel) else None

        built = _build_cuda_kernel(force_rebuild=force_rebuild)
        if built is None:
            _CACHED_CUDA_KERNEL = None
            return None
        try:
            lib = ctypes.CDLL(str(built))
            ver = _bind_cuda_symbols(lib)
            if ver < 301:
                _CACHED_CUDA_KERNEL = None
                return None
            kern = NativeCudaMoeKernel(lib=lib, path=built, version=ver)
            _CACHED_CUDA_KERNEL = kern
            return kern
        except (OSError, AttributeError):
            _CACHED_CUDA_KERNEL = None
            return None


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.bfloat16:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.float32:
        return 2
    return -1


def _same_cuda_device(dev: torch.device, *tensors: torch.Tensor | None) -> bool:
    if dev.type != "cuda":
        return False
    return all(t is None or (t.is_cuda and t.device == dev) for t in tensors)


def _is_row_strided_2d_view(t: torch.Tensor, n_rows: int, d_dim: int) -> tuple[bool, int]:
    if t.shape[-1] != d_dim or t.numel() != n_rows * d_dim or t.stride(-1) != 1:
        return False, 0
    if n_rows <= 1:
        return True, d_dim
    if t.ndim < 2:
        return False, 0
    row_stride = int(t.stride(-2))
    if row_stride < d_dim or row_stride > 0x7FFFFFFF:
        return False, 0
    expected = row_stride
    for axis in range(t.ndim - 2, 0, -1):
        expected *= int(t.shape[axis])
        if int(t.stride(axis - 1)) != expected:
            return False, 0
    return True, row_stride


def cuda_moe_int4_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_packed: torch.Tensor,
    up_scales: torch.Tensor,
    down_packed: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    is_w4a8: bool,
    kernel: NativeCudaMoeKernel | None,
) -> torch.Tensor | None:
    if kernel is None or kernel.version < 301:
        return None
    if hidden_states.ndim != 2 or top_k_index.ndim != 2 or top_k_weights.ndim != 2:
        return None
    dev = hidden_states.device
    if not _same_cuda_device(dev, top_k_index, top_k_weights, up_packed, up_scales, down_packed, down_scales):
        return None

    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(top_k_index.shape[1])
    if top_k_index.shape[0] != t_dim or top_k_weights.shape != (t_dim, top_k) or top_k > 1024:
        return None

    x_dt = _dtype_code(hidden_states.dtype)
    w_dt = _dtype_code(top_k_weights.dtype)
    if x_dt < 0 or w_dt < 0 or top_k_index.dtype not in (torch.int32, torch.int64):
        return None
    if up_packed.dtype != torch.uint8 or down_packed.dtype != torch.uint8:
        return None
    if up_scales.dtype != torch.bfloat16 or down_scales.dtype != torch.bfloat16:
        return None
    if not (
        up_packed.is_contiguous()
        and up_scales.is_contiguous()
        and down_packed.is_contiguous()
        and down_scales.is_contiguous()
    ):
        return None
    if k_dim <= 0 or (k_dim & 63) != 0 or up_packed.ndim != 4:
        return None
    e_dim, m_dim = int(up_packed.shape[0]), int(up_packed.shape[1])
    if e_dim <= 0 or m_dim <= 0 or (m_dim & 63) != 0:
        return None
    if up_packed.shape != (e_dim, m_dim, k_dim // 64, 32) or up_scales.shape != (e_dim, m_dim, k_dim // 64):
        return None
    if down_packed.shape != (e_dim, k_dim, m_dim // 64, 32) or down_scales.shape != (e_dim, k_dim, m_dim // 64):
        return None
    if (up_packed.data_ptr() & 3) != 0 or (down_packed.data_ptr() & 3) != 0:
        return None
    if (k_dim + 16) * 4 > 49152 or (m_dim + 16) * 4 > 49152:
        return None
    if t_dim == 0 or top_k == 0:
        return torch.zeros_like(hidden_states)

    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    idx_c = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
    w_c = top_k_weights if top_k_weights.is_contiguous() else top_k_weights.contiguous()

    t_chunk = min(256, 65535 // top_k)
    if t_chunk <= 0:
        return None
    t_cap = min(t_dim, t_chunk)
    h_ws = torch.empty((t_cap * top_k, m_dim), dtype=torch.float32, device=dev)
    o_ws = torch.empty((t_cap * top_k, k_dim), dtype=torch.float32, device=dev)
    out = torch.empty_like(x_c)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream

    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_moe_int4_forward(
                ctypes.c_void_p(x_c.data_ptr()),
                ctypes.c_void_p(idx_c.data_ptr()),
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(up_packed.data_ptr()),
                ctypes.c_void_p(up_scales.data_ptr()),
                ctypes.c_void_p(down_packed.data_ptr()),
                ctypes.c_void_p(down_scales.data_ptr()),
                ctypes.c_void_p(h_ws.data_ptr()),
                ctypes.c_void_p(o_ws.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                t_dim,
                k_dim,
                m_dim,
                e_dim,
                top_k,
                x_dt,
                w_dt,
                1 if idx_c.dtype == torch.int64 else 0,
                1 if is_relu2 else 0,
                1 if is_w4a8 else 0,
                ctypes.c_void_p(stream_ptr),
            )
        )
    return out if rc == 0 else None


def cuda_moe_ternary_forward(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    up_q2: torch.Tensor,
    up_scales: torch.Tensor,
    down_q2: torch.Tensor,
    down_scales: torch.Tensor,
    is_relu2: bool,
    kernel: NativeCudaMoeKernel | None,
) -> torch.Tensor | None:
    if kernel is None or kernel.version < 301:
        return None
    if hidden_states.ndim != 2 or top_k_index.ndim != 2 or top_k_weights.ndim != 2:
        return None
    dev = hidden_states.device
    if not _same_cuda_device(dev, top_k_index, top_k_weights, up_q2, up_scales, down_q2, down_scales):
        return None

    t_dim, k_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(top_k_index.shape[1])
    if top_k_index.shape[0] != t_dim or top_k_weights.shape != (t_dim, top_k) or top_k > 1024:
        return None

    x_dt = _dtype_code(hidden_states.dtype)
    w_dt = _dtype_code(top_k_weights.dtype)
    if x_dt < 0 or w_dt < 0 or top_k_index.dtype not in (torch.int32, torch.int64):
        return None
    if up_q2.dtype != torch.uint8 or down_q2.dtype != torch.uint8:
        return None
    if up_scales.dtype != torch.float16 or down_scales.dtype != torch.float16:
        return None
    if not (
        up_q2.is_contiguous()
        and up_scales.is_contiguous()
        and down_q2.is_contiguous()
        and down_scales.is_contiguous()
    ):
        return None
    if k_dim <= 0 or (k_dim & 63) != 0 or up_q2.ndim != 4:
        return None
    e_dim, m_dim = int(up_q2.shape[0]), int(up_q2.shape[1])
    if e_dim <= 0 or m_dim <= 0 or (m_dim & 63) != 0:
        return None
    if up_q2.shape != (e_dim, m_dim, k_dim // 64, 16) or up_scales.shape != (e_dim, m_dim, k_dim // 64):
        return None
    if down_q2.shape != (e_dim, k_dim, m_dim // 64, 16) or down_scales.shape != (e_dim, k_dim, m_dim // 64):
        return None
    if (up_q2.data_ptr() & 3) != 0 or (down_q2.data_ptr() & 3) != 0:
        return None
    if (k_dim + 16) * 4 > 49152 or (m_dim + 16) * 4 > 49152:
        return None
    if t_dim == 0 or top_k == 0:
        return torch.zeros_like(hidden_states)

    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    idx_c = top_k_index if top_k_index.is_contiguous() else top_k_index.contiguous()
    w_c = top_k_weights if top_k_weights.is_contiguous() else top_k_weights.contiguous()

    t_chunk = min(256, 65535 // top_k)
    if t_chunk <= 0:
        return None
    t_cap = min(t_dim, t_chunk)
    h_ws = torch.empty((t_cap * top_k, m_dim), dtype=torch.float32, device=dev)
    o_ws = torch.empty((t_cap * top_k, k_dim), dtype=torch.float32, device=dev)
    out = torch.empty_like(x_c)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream

    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_moe_ternary_forward(
                ctypes.c_void_p(x_c.data_ptr()),
                ctypes.c_void_p(idx_c.data_ptr()),
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(up_q2.data_ptr()),
                ctypes.c_void_p(up_scales.data_ptr()),
                ctypes.c_void_p(down_q2.data_ptr()),
                ctypes.c_void_p(down_scales.data_ptr()),
                ctypes.c_void_p(h_ws.data_ptr()),
                ctypes.c_void_p(o_ws.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                t_dim,
                k_dim,
                m_dim,
                e_dim,
                top_k,
                x_dt,
                w_dt,
                1 if idx_c.dtype == torch.int64 else 0,
                1 if is_relu2 else 0,
                ctypes.c_void_p(stream_ptr),
            )
        )
    return out if rc == 0 else None


def cuda_rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    kernel: NativeCudaMoeKernel | None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if kernel is None or kernel.version < 300 or x.ndim < 1:
        return None
    dev = x.device
    if not _same_cuda_device(dev, weight, out):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return None
    d_dim = int(x.shape[-1])
    if d_dim <= 0 or weight.shape != (d_dim,):
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    n_rows = int(x_c.numel() // d_dim)
    if n_rows > 0x7FFFFFFF:
        return None
    if out is not None:
        if out.dtype != torch.bfloat16 or not out.is_contiguous() or out.shape != x_c.shape:
            return None
        dst = out
    else:
        dst = torch.empty_like(x_c)
    if n_rows == 0:
        return dst
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_rmsnorm_bf16(
                ctypes.c_void_p(x_c.data_ptr()),
                ctypes.c_void_p(weight.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                n_rows,
                d_dim,
                float(eps),
                ctypes.c_void_p(stream_ptr),
            )
        )
    return dst if rc == 0 else None


def cuda_rmsnorm_gated_bf16(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
    kernel: NativeCudaMoeKernel | None,
) -> torch.Tensor | None:
    if kernel is None or kernel.version < 300 or x.ndim < 1:
        return None
    dev = x.device
    if not _same_cuda_device(dev, gate, weight):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return None
    d_dim = int(x.shape[-1])
    gs = int(group_size)
    if d_dim <= 0 or gs <= 0 or (d_dim % gs) != 0 or (d_dim // gs) > 65535 or weight.shape != (d_dim,):
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    n_rows = int(x_c.numel() // d_dim)
    if n_rows > 0x7FFFFFFF:
        return None

    g_keep: torch.Tensor | None = None
    g_ptr = 0
    g_stride = d_dim
    if gate is not None:
        if gate.dtype != torch.bfloat16 or gate.shape != x_c.shape:
            return None
        ok_strided, stride_2d = _is_row_strided_2d_view(gate, n_rows, d_dim)
        if ok_strided:
            g_keep = gate
            g_ptr = gate.data_ptr()
            g_stride = stride_2d
        else:
            g_keep = gate.contiguous()
            g_ptr = g_keep.data_ptr()
            g_stride = d_dim

    dst = torch.empty_like(x_c)
    if n_rows == 0:
        return dst
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_rmsnorm_gated_bf16(
                ctypes.c_void_p(x_c.data_ptr()),
                ctypes.c_void_p(g_ptr),
                g_stride,
                ctypes.c_void_p(weight.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                n_rows,
                d_dim,
                gs,
                float(eps),
                ctypes.c_void_p(stream_ptr),
            )
        )
    _ = g_keep
    return dst if rc == 0 else None


def cuda_moe_err_norm_mod_bf16(
    h_cur: torch.Tensor,
    h_0: torch.Tensor,
    block_w: torch.Tensor,
    err_w: torch.Tensor,
    err_scale: torch.Tensor,
    eps_block: float,
    eps_err: float,
    kernel: NativeCudaMoeKernel | None,
) -> torch.Tensor | None:
    if kernel is None or kernel.version < 300 or h_cur.ndim < 1:
        return None
    dev = h_cur.device
    if not _same_cuda_device(dev, h_0, block_w, err_w, err_scale):
        return None
    if (
        h_cur.dtype != torch.bfloat16
        or h_0.dtype != torch.bfloat16
        or block_w.dtype != torch.bfloat16
        or err_w.dtype != torch.bfloat16
        or err_scale.dtype != torch.float32
    ):
        return None
    if h_0.shape != h_cur.shape or not block_w.is_contiguous() or not err_w.is_contiguous() or err_scale.numel() < 1:
        return None
    d_dim = int(h_cur.shape[-1])
    if d_dim <= 0 or block_w.shape != (d_dim,) or err_w.shape != (d_dim,):
        return None
    hc = h_cur if h_cur.is_contiguous() else h_cur.contiguous()
    h0 = h_0 if h_0.is_contiguous() else h_0.contiguous()
    n_rows = int(hc.numel() // d_dim)
    if n_rows > 0x7FFFFFFF:
        return None
    dst = torch.empty_like(hc)
    if n_rows == 0:
        return dst
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_moe_err_norm_mod_bf16(
                ctypes.c_void_p(hc.data_ptr()),
                ctypes.c_void_p(h0.data_ptr()),
                ctypes.c_void_p(block_w.data_ptr()),
                ctypes.c_void_p(err_w.data_ptr()),
                ctypes.c_void_p(err_scale.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                n_rows,
                d_dim,
                float(eps_block),
                float(eps_err),
                ctypes.c_void_p(stream_ptr),
            )
        )
    return dst if rc == 0 else None


def cuda_moe_rec_epilogue_bf16(
    h_cur: torch.Tensor,
    shared_delta: torch.Tensor | None,
    assoc_delta: torch.Tensor,
    shared_gate: torch.Tensor | None,
    scaling: float,
    kernel: NativeCudaMoeKernel | None,
) -> torch.Tensor | None:
    if kernel is None or kernel.version < 300:
        return None
    dev = h_cur.device
    if not _same_cuda_device(dev, shared_delta, assoc_delta, shared_gate):
        return None
    if h_cur.dtype != torch.bfloat16 or assoc_delta.dtype != torch.bfloat16 or assoc_delta.shape != h_cur.shape:
        return None
    if (shared_delta is None) != (shared_gate is None):
        return None
    total = int(h_cur.numel())
    if total > 0x7FFFFFFF:
        return None
    hc = h_cur if h_cur.is_contiguous() else h_cur.contiguous()
    ad = assoc_delta if assoc_delta.is_contiguous() else assoc_delta.contiguous()
    sd_keep: torch.Tensor | None = None
    sd_ptr = 0
    sg_ptr = 0
    if shared_delta is not None and shared_gate is not None:
        if (
            shared_delta.dtype != torch.bfloat16
            or shared_delta.shape != h_cur.shape
            or shared_gate.dtype != torch.float32
            or shared_gate.numel() < 1
        ):
            return None
        sd_keep = shared_delta if shared_delta.is_contiguous() else shared_delta.contiguous()
        sd_ptr = sd_keep.data_ptr()
        sg_ptr = shared_gate.data_ptr()

    dst = torch.empty_like(hc)
    if total == 0:
        return dst
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_moe_rec_epilogue_bf16(
                ctypes.c_void_p(hc.data_ptr()),
                ctypes.c_void_p(sd_ptr),
                ctypes.c_void_p(ad.data_ptr()),
                ctypes.c_void_p(sg_ptr),
                float(scaling),
                ctypes.c_void_p(dst.data_ptr()),
                total,
                ctypes.c_void_p(stream_ptr),
            )
        )
    _ = sd_keep
    return dst if rc == 0 else None


def cuda_relu2_bf16(x: torch.Tensor, kernel: NativeCudaMoeKernel | None) -> torch.Tensor | None:
    if kernel is None or kernel.version < 300 or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    total = int(x.numel())
    if total > 0x7FFFFFFF:
        return None
    xc = x if x.is_contiguous() else x.contiguous()
    dst = torch.empty_like(xc)
    if total == 0:
        return dst
    dev = xc.device
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_relu2_bf16(
                ctypes.c_void_p(xc.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                total,
                ctypes.c_void_p(stream_ptr),
            )
        )
    return dst if rc == 0 else None


def cuda_rank_recurrent_bf16(
    z: torch.Tensor,
    step_ptrs: tuple[int, int, int, int, int, int, int, int],
    n_steps: int,
    eps: float,
    kernel: NativeCudaMoeKernel | None,
) -> torch.Tensor | None:
    if (
        kernel is None
        or kernel.version < 300
        or not z.is_cuda
        or z.dtype != torch.bfloat16
        or z.ndim < 1
        or n_steps < 1
        or n_steps > 4
        or len(step_ptrs) < 8
    ):
        return None
    rank = int(z.shape[-1])
    if rank <= 0 or rank > 128:
        return None
    for idx in range(n_steps):
        if int(step_ptrs[2 * idx]) == 0 or int(step_ptrs[2 * idx + 1]) == 0:
            return None
    zc = z if z.is_contiguous() else z.contiguous()
    n_rows = int(zc.numel() // rank)
    if n_rows > 0x7FFFFFFF:
        return None
    dst = torch.empty_like(zc)
    if n_rows == 0:
        return dst
    dev = zc.device
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_rank_recurrent_bf16(
                ctypes.c_void_p(int(zc.data_ptr())),
                ctypes.c_void_p(int(dst.data_ptr())),
                n_rows,
                rank,
                int(n_steps),
                float(eps),
                ctypes.c_void_p(int(step_ptrs[0])),
                ctypes.c_void_p(int(step_ptrs[1])),
                ctypes.c_void_p(int(step_ptrs[2])),
                ctypes.c_void_p(int(step_ptrs[3])),
                ctypes.c_void_p(int(step_ptrs[4])),
                ctypes.c_void_p(int(step_ptrs[5])),
                ctypes.c_void_p(int(step_ptrs[6])),
                ctypes.c_void_p(int(step_ptrs[7])),
                ctypes.c_void_p(stream_ptr),
            )
        )
    return dst if rc == 0 else None


def cuda_topk_router(
    hidden_states: torch.Tensor,
    weight_f32: torch.Tensor,
    bias_f32: torch.Tensor | None,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    kernel: NativeCudaMoeKernel | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if kernel is None or kernel.version < 300 or hidden_states.ndim < 1 or weight_f32.ndim != 2:
        return None
    dev = hidden_states.device
    if not _same_cuda_device(dev, weight_f32, bias_f32):
        return None
    if _dtype_code(hidden_states.dtype) < 0 or weight_f32.dtype != torch.float32 or not weight_f32.is_contiguous():
        return None
    k_dim = int(hidden_states.shape[-1])
    e_dim = int(weight_f32.shape[0])
    tk = int(top_k)
    if k_dim <= 0 or weight_f32.shape[1] != k_dim or e_dim <= 0 or e_dim > 256 or tk <= 0 or tk > min(16, e_dim):
        return None
    if bias_f32 is not None and (
        bias_f32.dtype != torch.float32 or not bias_f32.is_contiguous() or bias_f32.shape != (e_dim,)
    ):
        return None

    n_rows = int(hidden_states.numel() // k_dim)
    if n_rows > 0x7FFFFFFF:
        return None
    out_idx = torch.empty((n_rows, tk), dtype=torch.int32, device=dev)
    out_w = torch.empty((n_rows, tk), dtype=torch.float32, device=dev)
    if n_rows == 0:
        return out_w, out_idx

    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    bias_ptr = bias_f32.data_ptr() if bias_f32 is not None else 0

    with _cuda_device_guard(dev):
        if (
            hidden_states.dtype == torch.bfloat16
            and n_rows <= 32
            and (k_dim & 3) == 0
            and k_dim * 4 <= 49152
            and (weight_f32.data_ptr() & 15) == 0
        ):
            xc = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
            logits_ws = torch.empty((n_rows, e_dim), dtype=torch.float32, device=dev)
            rc = int(
                kernel.lib.edama_cuda_topk_router(
                    ctypes.c_void_p(xc.data_ptr()),
                    0,
                    ctypes.c_void_p(weight_f32.data_ptr()),
                    ctypes.c_void_p(bias_ptr),
                    ctypes.c_void_p(logits_ws.data_ptr()),
                    ctypes.c_void_p(out_idx.data_ptr()),
                    ctypes.c_void_p(out_w.data_ptr()),
                    n_rows,
                    k_dim,
                    e_dim,
                    tk,
                    1 if norm_topk_prob else 0,
                    float(routed_scaling_factor),
                    ctypes.c_void_p(stream_ptr),
                )
            )
        else:
            with torch.autocast(device_type="cuda", enabled=False):
                logits = torch.nn.functional.linear(hidden_states.reshape(n_rows, k_dim).float(), weight_f32).contiguous()
            if logits.dtype != torch.float32:
                return None
            rc = int(
                kernel.lib.edama_cuda_topk_router(
                    ctypes.c_void_p(logits.data_ptr()),
                    1,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(bias_ptr),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(out_idx.data_ptr()),
                    ctypes.c_void_p(out_w.data_ptr()),
                    n_rows,
                    k_dim,
                    e_dim,
                    tk,
                    1 if norm_topk_prob else 0,
                    float(routed_scaling_factor),
                    ctypes.c_void_p(stream_ptr),
                )
            )
    return (out_w, out_idx) if rc == 0 else None


def cuda_mamba2_step_bf16(
    projected_states: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    rec_state: torch.Tensor,
    A_log: torch.Tensor,
    D_param: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor,
    inter_dim: int,
    conv_dim: int,
    n_heads: int,
    head_dim: int,
    n_groups: int,
    ssm_dim: int,
    norm_eps: float,
    kernel: NativeCudaMoeKernel | None,
    step_conv_out: torch.Tensor | None = None,
    step_rec_out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if (
        kernel is None
        or kernel.version < 300
        or projected_states.ndim not in (2, 3)
        or (projected_states.ndim == 3 and projected_states.shape[0] != 1)
        or projected_states.dtype != torch.bfloat16
        or conv_state.dtype != torch.bfloat16
        or rec_state.dtype != torch.float32
        or int(ssm_dim) != 128
    ):
        return None
    dev = projected_states.device
    if not _same_cuda_device(
        dev,
        conv_state,
        conv_weight,
        conv_bias,
        rec_state,
        A_log,
        D_param,
        dt_bias,
        norm_weight,
        step_conv_out,
        step_rec_out,
    ):
        return None

    inter_d, conv_d = int(inter_dim), int(conv_dim)
    nh, hd, ng, sd = int(n_heads), int(head_dim), int(n_groups), int(ssm_dim)
    if (
        nh <= 0
        or nh > 65535
        or hd <= 0
        or ng <= 0
        or ng > 65535
        or (nh % ng) != 0
        or inter_d != nh * hd
        or (inter_d & 3) != 0
        or (inter_d % ng) != 0
        or conv_d != inter_d + 2 * ng * sd
    ):
        return None
    if not conv_state.is_contiguous() or conv_state.numel() < conv_d * 4:
        return None
    if not rec_state.is_contiguous() or rec_state.numel() < nh * hd * sd or (rec_state.data_ptr() & 15) != 0:
        return None

    pc = projected_states if projected_states.is_contiguous() else projected_states.contiguous()
    t_dim = int(pc.shape[1]) if pc.ndim == 3 else int(pc.shape[0])
    p_stride = int(pc.shape[-1])
    if p_stride < inter_d + conv_d + nh:
        return None
    if step_conv_out is not None and (
        step_conv_out.dtype != torch.bfloat16
        or not step_conv_out.is_contiguous()
        or step_conv_out.numel() < t_dim * conv_d * 4
    ):
        return None
    if step_rec_out is not None and (
        step_rec_out.dtype != torch.float32
        or not step_rec_out.is_contiguous()
        or step_rec_out.numel() < t_dim * nh * hd * sd
        or (step_rec_out.data_ptr() & 15) != 0
    ):
        return None

    cw = (
        conv_weight
        if (conv_weight.dtype == torch.bfloat16 and conv_weight.is_contiguous())
        else conv_weight.to(torch.bfloat16).contiguous()
    )
    cb_t = (
        None
        if conv_bias is None
        else (
            conv_bias
            if (conv_bias.dtype == torch.bfloat16 and conv_bias.is_contiguous())
            else conv_bias.to(torch.bfloat16).contiguous()
        )
    )
    a_t = A_log if (A_log.dtype == torch.float32 and A_log.is_contiguous()) else A_log.float().contiguous()
    d_t = (
        None
        if D_param is None
        else (D_param if (D_param.dtype == torch.float32 and D_param.is_contiguous()) else D_param.float().contiguous())
    )
    dtb_t = (
        None
        if dt_bias is None
        else (dt_bias if (dt_bias.dtype == torch.float32 and dt_bias.is_contiguous()) else dt_bias.float().contiguous())
    )
    nw_t = (
        norm_weight
        if (norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous())
        else norm_weight.to(torch.bfloat16).contiguous()
    )

    if cw.numel() < conv_d * 4 or a_t.numel() < nh or nw_t.numel() != inter_d:
        return None
    if cb_t is not None and cb_t.numel() < conv_d:
        return None
    if d_t is not None and d_t.numel() < nh:
        return None
    if dtb_t is not None and dtb_t.numel() < nh:
        return None

    out_shape = (1, t_dim, inter_d) if pc.ndim == 3 else (t_dim, inter_d)
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
    if t_dim == 0:
        return out

    conv_ws = torch.empty((t_dim, conv_d), dtype=torch.bfloat16, device=dev)
    scan_ws = torch.empty((t_dim, inter_d), dtype=torch.bfloat16, device=dev)
    if (conv_ws.data_ptr() & 7) != 0:
        return None

    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    cb_ptr = cb_t.data_ptr() if cb_t is not None else 0
    d_ptr = d_t.data_ptr() if d_t is not None else 0
    dtb_ptr = dtb_t.data_ptr() if dtb_t is not None else 0
    sc_ptr = step_conv_out.data_ptr() if step_conv_out is not None else 0
    sr_ptr = step_rec_out.data_ptr() if step_rec_out is not None else 0

    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_mamba2_step_bf16(
                ctypes.c_void_p(pc.data_ptr()),
                p_stride,
                ctypes.c_void_p(conv_state.data_ptr()),
                ctypes.c_void_p(sc_ptr),
                ctypes.c_void_p(cw.data_ptr()),
                ctypes.c_void_p(cb_ptr),
                ctypes.c_void_p(rec_state.data_ptr()),
                ctypes.c_void_p(sr_ptr),
                ctypes.c_void_p(a_t.data_ptr()),
                ctypes.c_void_p(d_ptr),
                ctypes.c_void_p(dtb_ptr),
                ctypes.c_void_p(nw_t.data_ptr()),
                ctypes.c_void_p(conv_ws.data_ptr()),
                ctypes.c_void_p(scan_ws.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                t_dim,
                inter_d,
                conv_d,
                nh,
                hd,
                ng,
                sd,
                float(norm_eps),
                ctypes.c_void_p(stream_ptr),
            )
        )
    return out if rc == 0 else None


def cuda_gqa_decode_bf16(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cur_pos_i32: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    max_cache_len: int,
    scale: float,
    advance_pos: int,
    kernel: NativeCudaMoeKernel | None,
) -> torch.Tensor | None:
    if (
        kernel is None
        or kernel.version < 300
        or int(head_dim) != 128
        or q.ndim not in (2, 3)
        or (q.ndim == 3 and q.shape[0] != 1)
    ):
        return None
    dev = q.device
    if not _same_cuda_device(dev, k_new, v_new, k_cache, v_cache, cur_pos_i32):
        return None
    if (
        q.dtype != torch.bfloat16
        or k_new.dtype != torch.bfloat16
        or v_new.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or cur_pos_i32.dtype != torch.int32
    ):
        return None
    if not k_cache.is_contiguous() or not v_cache.is_contiguous() or cur_pos_i32.numel() < 1:
        return None

    nq, nkv, mlen = int(n_q_heads), int(n_kv_heads), int(max_cache_len)
    if nq <= 0 or nkv <= 0 or (nq % nkv) != 0 or mlen <= 0:
        return None
    if k_cache.numel() < mlen * nkv * 128 or v_cache.numel() < mlen * nkv * 128:
        return None

    qc = q if q.is_contiguous() else q.contiguous()
    kc = k_new if k_new.is_contiguous() else k_new.contiguous()
    vc = v_new if v_new.is_contiguous() else v_new.contiguous()
    t_dim = int(qc.shape[1]) if qc.ndim == 3 else int(qc.shape[0])
    if t_dim > 65535 or int(qc.shape[-1]) != nq * 128:
        return None
    if kc.numel() != t_dim * nkv * 128 or vc.numel() != t_dim * nkv * 128:
        return None
    if (qc.data_ptr() & 7) != 0 or (k_cache.data_ptr() & 7) != 0 or (v_cache.data_ptr() & 7) != 0:
        return None

    out = torch.empty_like(qc)
    if t_dim == 0:
        return out
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    with _cuda_device_guard(dev):
        rc = int(
            kernel.lib.edama_cuda_gqa_decode_bf16(
                ctypes.c_void_p(qc.data_ptr()),
                ctypes.c_void_p(kc.data_ptr()),
                ctypes.c_void_p(vc.data_ptr()),
                ctypes.c_void_p(k_cache.data_ptr()),
                ctypes.c_void_p(v_cache.data_ptr()),
                ctypes.c_void_p(cur_pos_i32.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                t_dim,
                nq,
                nkv,
                128,
                mlen,
                float(scale),
                int(advance_pos),
                ctypes.c_void_p(stream_ptr),
            )
        )
    return out if rc == 0 else None
