from __future__ import annotations

import platform
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from test_cpu_moe_kernel import _ref_int4, _ref_ternary, _tiny_cfg
from transformers import NemotronHConfig
from transformers.activations import ACT2FN
from transformers.models.nemotron_h.modeling_nemotron_h import (
    NemotronHMamba2Mixer,
    NemotronHRMSNorm,
    NemotronHRMSNormGated,
    NemotronHTopkRouter,
)

import edama_studio.cuda_moe as cuda_moe
from edama_ft.compact_moe import Int4NemotronHExperts
from edama_ft.routed_experts import QuantizedExperts
from edama_ft.ternary_moe import TernaryNemotronHExperts, solve_optimal_ternary_group64
from edama_ft.w4a8_moe import W4A8NemotronHExperts, solve_optimal_int4_group64
from edama_studio.cpu_moe import install_hybrid_cpu_moe_patches, remove_hybrid_cpu_moe_patches
from edama_studio.cuda_moe import (
    cuda_gqa_decode_bf16,
    cuda_mamba2_step_bf16,
    cuda_moe_err_norm_mod_bf16,
    cuda_moe_int4_forward,
    cuda_moe_rec_epilogue_bf16,
    cuda_moe_ternary_forward,
    cuda_rank_recurrent_bf16,
    cuda_relu2_bf16,
    cuda_rmsnorm_bf16,
    cuda_rmsnorm_gated_bf16,
    cuda_topk_router,
    is_gpu_moe_cuda_enabled,
    load_native_cuda_moe,
)

KINDS = {"ternary": TernaryNemotronHExperts, "int4": Int4NemotronHExperts, "w4a8": W4A8NemotronHExperts}


def _has_cuda_toolchain() -> bool:
    if not torch.cuda.is_available() or not cuda_moe._find_nvcc_candidates():
        return False
    if platform.system().lower() == "windows" and shutil.which("cl") is None and cuda_moe._find_vcvars64() is None:
        return False
    return True


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA GPU 0")
needs_nvcc = pytest.mark.skipif(not _has_cuda_toolchain(), reason="needs CUDA GPU 0 and nvcc toolchain")


def _build_gpu_experts(kind: str, act: str = "relu2", seed: int = 17, cfg=None) -> QuantizedExperts:
    cfg = cfg or _tiny_cfg()
    cfg.mlp_hidden_act = act
    torch.manual_seed(seed)
    dev = torch.device("cuda:0")
    experts = KINDS[kind](cfg, storage_device=dev, pin_memory=False).eval()
    solve = solve_optimal_ternary_group64 if kind == "ternary" else solve_optimal_int4_group64
    codes_up, scales_up, codes_down, scales_down = experts.matrices()
    for codes, scales, rows, cols in (
        (codes_up, scales_up, cfg.moe_intermediate_size, cfg.hidden_size),
        (codes_down, scales_down, cfg.hidden_size, cfg.moe_intermediate_size),
    ):
        weight = torch.randn(cfg.n_routed_experts, rows, cols, dtype=torch.bfloat16) * 0.12
        packed, packed_scales, _ = solve(weight, group_size=64)
        codes.copy_(packed.to(dev))
        scales.copy_(packed_scales.to(dev))
    return experts


def test_source_only_layout_has_no_duplicate_cu_or_binaries() -> None:
    pkg_csrc = Path(cuda_moe.__file__).resolve().parent / "csrc"
    repo_root = pkg_csrc.parents[2]
    assert (pkg_csrc / "edama_cuda_moe.cu").is_file()
    assert not (pkg_csrc / "edama_cuda_moe.fatbin").exists()
    assert not (pkg_csrc / "edama_cuda_driver_loader.cpp").exists()
    assert not (repo_root / "csrc" / "edama_cuda_moe.cu").exists()


@needs_gpu
def test_gpu_moe_falls_back_cleanly_when_no_nvcc(monkeypatch) -> None:
    dev = torch.device("cuda:0")
    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")
    monkeypatch.setattr(cuda_moe, "_find_nvcc_candidates", lambda: [])
    monkeypatch.setattr(cuda_moe, "_CACHED_CUDA_KERNEL", False)

    assert load_native_cuda_moe(force_rebuild=True) is None
    for kind in ("ternary", "int4", "w4a8"):
        experts = _build_gpu_experts(kind, seed=19).eval()
        info = install_hybrid_cpu_moe_patches(experts)
        assert info["gpu_moe_layers"] == 1
        assert info["patched_gpu_layers"] == 0
        assert info["gpu_backend"] == "pytorch_fallback"

        x = torch.randn(5, experts.input_dim, device=dev, dtype=torch.float32)
        idx = torch.tensor([[0, 1, 2], [2, -1, 99], [3, 3, 3], [4, 5, 6], [7, 0, 1]], device=dev, dtype=torch.long)
        w = torch.full((5, 3), 1.0 / 3.0, device=dev, dtype=torch.float32)
        with torch.no_grad():
            got = experts(x, idx, w).cpu()

        cpu_ex = _build_gpu_experts(kind, seed=19).eval()
        for name, buf in list(cpu_ex._buffers.items()):
            cpu_ex._buffers[name] = buf.cpu()
        ref = (
            _ref_ternary(cpu_ex, x.cpu(), idx.cpu(), w.cpu())
            if kind == "ternary"
            else _ref_int4(cpu_ex, x.cpu(), idx.cpu(), w.cpu(), is_w4a8=(kind == "w4a8"))
        )
        assert torch.allclose(got, ref, atol=2e-4, rtol=2e-4)
        remove_hybrid_cpu_moe_patches(experts)


@needs_nvcc
def test_nvcc_builds_native_v301_and_honors_backend_toggle(monkeypatch) -> None:
    monkeypatch.delenv("EDAMA_GPU_MOE_BACKEND", raising=False)
    assert is_gpu_moe_cuda_enabled() is False

    kern = load_native_cuda_moe(force_rebuild=True)
    assert kern is not None, "Expected nvcc to build edama_cuda_moe from canonical .cu source"
    assert kern.version >= 301
    assert kern.path.is_file()

    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "pytorch")
    assert is_gpu_moe_cuda_enabled() is False
    assert load_native_cuda_moe() is None

    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")
    assert is_gpu_moe_cuda_enabled() is True
    kern_again = load_native_cuda_moe()
    assert kern_again is kern


@needs_nvcc
@pytest.mark.parametrize(
    ("kind", "act", "dtype", "tokens"),
    [
        ("ternary", "relu2", torch.float32, 0),
        ("ternary", "relu2", torch.bfloat16, 1),
        ("ternary", "silu", torch.float16, 40),
        ("ternary", "relu2", torch.float32, 300),
        ("int4", "relu2", torch.bfloat16, 5),
        ("int4", "silu", torch.float16, 40),
        ("int4", "relu2", torch.float32, 300),
        ("w4a8", "relu2", torch.bfloat16, 1),
        ("w4a8", "silu", torch.float16, 5),
        ("w4a8", "relu2", torch.float32, 300),
    ],
)
def test_direct_cuda_moe_matches_dense_reference(
    kind: str,
    act: str,
    dtype: torch.dtype,
    tokens: int,
) -> None:
    kern = load_native_cuda_moe()
    assert kern is not None
    dev = torch.device("cuda:0")
    experts = _build_gpu_experts(kind, act=act, seed=23)
    cfg = _tiny_cfg()
    gen = torch.Generator().manual_seed(101 + tokens)
    x_cpu = torch.randn(tokens, cfg.hidden_size, generator=gen, dtype=torch.float32).to(dtype)
    idx_cpu = torch.randint(0, cfg.n_routed_experts, (tokens, cfg.num_experts_per_tok), generator=gen, dtype=torch.long)
    w_cpu = torch.rand(tokens, cfg.num_experts_per_tok, generator=gen, dtype=torch.float32)

    x = x_cpu.to(dev)
    idx = idx_cpu.to(dev)
    w = w_cpu.to(dev, dtype=dtype if tokens % 2 == 0 else torch.float32)
    up_c, up_s, dn_c, dn_s = experts.matrices()

    if kind == "ternary":
        got = cuda_moe_ternary_forward(x, idx, w, up_c, up_s, dn_c, dn_s, act == "relu2", kern)
        cpu_ex = _build_gpu_experts(kind, act=act, seed=23)
        for name, buf in list(cpu_ex._buffers.items()):
            cpu_ex._buffers[name] = buf.cpu()
        ref = _ref_ternary(cpu_ex, x_cpu.float(), idx_cpu, w.cpu().float())
    else:
        got = cuda_moe_int4_forward(x, idx, w, up_c, up_s, dn_c, dn_s, act == "relu2", kind == "w4a8", kern)
        cpu_ex = _build_gpu_experts(kind, act=act, seed=23)
        for name, buf in list(cpu_ex._buffers.items()):
            cpu_ex._buffers[name] = buf.cpu()
        ref = _ref_int4(cpu_ex, x_cpu.float(), idx_cpu, w.cpu().float(), is_w4a8=(kind == "w4a8"))

    assert got is not None and got.dtype == dtype and got.shape == x.shape
    tol = 2e-4 if dtype == torch.float32 else (2.5e-2 if dtype == torch.bfloat16 else 5e-3)
    assert torch.allclose(got.cpu().float(), ref, atol=tol, rtol=tol)


@needs_nvcc
@pytest.mark.parametrize("kind", ["ternary", "int4", "w4a8"])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_unbounded_invalid_and_duplicate_routes_are_deterministic(kind: str, idx_dtype: torch.dtype) -> None:
    kern = load_native_cuda_moe()
    assert kern is not None
    dev = torch.device("cuda:0")
    experts = _build_gpu_experts(kind, seed=37)
    up_c, up_s, dn_c, dn_s = experts.matrices()

    t_dim, top_k = 264, 4
    torch.manual_seed(77)
    x = torch.randn(t_dim, experts.input_dim, device=dev, dtype=torch.float32)
    idx = torch.randint(0, experts.num_experts, (t_dim, top_k), device=dev, dtype=idx_dtype)
    w = torch.randn(t_dim, top_k, device=dev, dtype=torch.float32)

    # Duplicate routes on one token must accumulate every slot in fixed slot order.
    idx[0] = torch.tensor([3, 3, 3, 3], device=dev, dtype=idx_dtype)
    w[0] = torch.tensor([0.15, -0.45, 0.85, 0.25], device=dev, dtype=torch.float32)

    # Out-of-bounds negative and >= E route IDs, plus NaN/Inf weights on invalid slots.
    idx[1, 0] = -1
    idx[1, 1] = experts.num_experts
    idx[1, 2] = -999999
    w[1, 0] = float("nan")
    w[1, 1] = float("inf")
    w[1, 2] = -float("inf")

    # All-invalid row must produce exact zeros.
    idx[2] = torch.tensor([-5, experts.num_experts + 10, -1, 9999], device=dev, dtype=idx_dtype)
    w[2] = torch.tensor([1.0, 2.0, float("nan"), 4.0], device=dev, dtype=torch.float32)

    if idx_dtype == torch.int64:
        # High-bit 64-bit values whose low 32 bits fall inside [0, E) must not alias valid experts.
        idx[3, 0] = (1 << 32) + 2
        idx[3, 1] = -(1 << 33) + 1
        idx[3, 2] = torch.iinfo(torch.int64).max
        idx[3, 3] = torch.iinfo(torch.int64).min
        w[3] = 1.0

    def _run(xs: torch.Tensor, is_: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
        if kind == "ternary":
            out = cuda_moe_ternary_forward(xs, is_, ws, up_c, up_s, dn_c, dn_s, True, kern)
        else:
            out = cuda_moe_int4_forward(xs, is_, ws, up_c, up_s, dn_c, dn_s, True, kind == "w4a8", kern)
        assert out is not None
        return out

    first = _run(x, idx, w)
    assert torch.isfinite(first).all()
    assert not first[2].any(), "All-invalid route row must be exact zero"
    if idx_dtype == torch.int64:
        assert not first[3].any(), "64-bit out-of-range route IDs must not truncate into valid experts"

    # Bit-for-bit repeatability across repeated calls and chunk slicing (>256 boundary).
    for _ in range(10):
        assert torch.equal(_run(x, idx, w), first)
    part_a = _run(x[:130], idx[:130], w[:130])
    part_b = _run(x[130:], idx[130:], w[130:])
    assert torch.equal(torch.cat([part_a, part_b], dim=0), first)

    # Bit-for-bit parity on non-default stream and inside a captured CUDA Graph.
    alt_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(alt_stream):
        on_alt = _run(x[:8], idx[:8], w[:8])
    torch.cuda.current_stream(dev).wait_stream(alt_stream)
    assert torch.equal(on_alt, first[:8])

    sx = x[:5].clone()
    si = idx[:5].clone()
    sw = w[:5].clone()
    cap_stream = torch.cuda.Stream(device=dev)
    cap_stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            _ = _run(sx, si, sw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap_stream):
        g_out = _run(sx, si, sw)
    graph.replay()
    torch.cuda.current_stream(dev).wait_stream(cap_stream)
    assert torch.equal(g_out, first[:5])

    # Match 0.2.0 PyTorch QuantizedExperts reference (with sanitized NaN weights on invalid routes for check).
    w_clean = torch.where((idx >= 0) & (idx < experts.num_experts), w, 0.0)
    assert torch.equal(_run(x, idx, w_clean), first)
    py_ref = experts(x, idx.long(), w_clean)
    assert torch.allclose(first, py_ref, atol=2e-4, rtol=2e-4)


@needs_nvcc
def test_japanese_source_path_and_unwritable_cache_fail_closed(monkeypatch, tmp_path: Path) -> None:
    src_orig = Path(cuda_moe.__file__).resolve().parent / "csrc" / "edama_cuda_moe.cu"
    jp_src_dir = tmp_path / "Xに投稿するやつ_検証" / "csrc"
    jp_cache_dir = tmp_path / "キャッシュ_edama"
    jp_src_dir.mkdir(parents=True)
    jp_cu = jp_src_dir / "edama_cuda_moe.cu"
    jp_cu.write_bytes(src_orig.read_bytes())

    monkeypatch.delenv("EDAMA_GPU_MOE_BACKEND", raising=False)
    monkeypatch.setattr(cuda_moe, "_CU_PATH", jp_cu)
    monkeypatch.setattr(cuda_moe, "_CACHE_DIR", jp_cache_dir)
    monkeypatch.setattr(cuda_moe, "_CACHED_CUDA_KERNEL", False)

    kern_jp = load_native_cuda_moe(force_rebuild=True)
    assert kern_jp is not None and kern_jp.version >= 301 and kern_jp.path.is_file()

    # Point _CACHE_DIR to an existing regular file so mkdir fails with FileExistsError/OSError; must return None.
    blocked_file = tmp_path / "not_a_directory.bin"
    blocked_file.write_bytes(b"locked")
    monkeypatch.setattr(cuda_moe, "_CACHE_DIR", blocked_file / "subdir")
    monkeypatch.setattr(cuda_moe, "_CACHED_CUDA_KERNEL", False)
    assert load_native_cuda_moe(force_rebuild=True) is None

    # Broken/non-existent nvcc candidate must also return None cleanly without UnicodeDecodeError.
    monkeypatch.setattr(cuda_moe, "_CACHE_DIR", tmp_path / "empty_cache")
    monkeypatch.setattr(cuda_moe, "_CACHED_CUDA_KERNEL", False)
    monkeypatch.setattr(cuda_moe, "_find_nvcc_candidates", lambda: [str(tmp_path / "missing_nvcc.exe")])
    assert load_native_cuda_moe(force_rebuild=True) is None


@needs_nvcc
def test_opt_in_dispatch_prefill_threshold_gradients_and_fallbacks(monkeypatch) -> None:
    dev = torch.device("cuda:0")
    experts_i4 = _build_gpu_experts("int4", seed=51).eval()
    x = torch.randn(6, experts_i4.input_dim, device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, experts_i4.num_experts, (6, 3), device=dev, dtype=torch.long)
    w = torch.rand(6, 3, device=dev, dtype=torch.float32)

    monkeypatch.delenv("EDAMA_GPU_MOE_BACKEND", raising=False)
    with torch.no_grad():
        ref_py = experts_i4(x, idx, w)
    monkeypatch.setattr(
        cuda_moe,
        "cuda_moe_int4_forward",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must stay opt-in when unset")),
    )
    with torch.no_grad():
        assert torch.equal(experts_i4(x, idx, w), ref_py)
    monkeypatch.undo()

    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")
    calls = {"int4": 0, "ternary": 0}
    orig_i4 = cuda_moe.cuda_moe_int4_forward
    orig_q2 = cuda_moe.cuda_moe_ternary_forward

    def _spy_i4(*a, **kw):
        calls["int4"] += 1
        return orig_i4(*a, **kw)

    def _spy_q2(*a, **kw):
        calls["ternary"] += 1
        return orig_q2(*a, **kw)

    monkeypatch.setattr(cuda_moe, "cuda_moe_int4_forward", _spy_i4)
    monkeypatch.setattr(cuda_moe, "cuda_moe_ternary_forward", _spy_q2)

    info = install_hybrid_cpu_moe_patches(experts_i4, max_cuda_batch_tokens=8)
    assert info["gpu_moe_layers"] == 1
    assert info["patched_gpu_layers"] == 1
    assert info["gpu_backend"].startswith("cuda_fused_v")

    # Grad-enabled mode (even without requires_grad) and .train() mode (even under no_grad) must bypass CUDA kernel.
    with torch.enable_grad():
        _ = experts_i4(x, idx, w)
    assert calls["int4"] == 0, "torch.is_grad_enabled() must bypass fused inference kernel"

    experts_i4.train()
    with torch.no_grad():
        _ = experts_i4(x, idx, w)
    assert calls["int4"] == 0, "self.training=True must bypass fused inference kernel"
    experts_i4.eval()

    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "pytorch")
    with torch.no_grad():
        ref_py_f32 = experts_i4(x.float(), idx, w)
    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")

    with torch.no_grad():
        got_small = experts_i4(x, idx, w)
        got_small_f32 = experts_i4(x.float(), idx, w)
    assert calls["int4"] == 2
    assert torch.allclose(got_small, ref_py, atol=5e-2, rtol=5e-2)
    assert torch.allclose(got_small_f32, ref_py_f32, atol=1e-4, rtol=1e-4)

    x_large = torch.randn(16, experts_i4.input_dim, device=dev, dtype=torch.bfloat16)
    idx_large = torch.randint(0, experts_i4.num_experts, (16, 3), device=dev, dtype=torch.long)
    w_large = torch.rand(16, 3, device=dev, dtype=torch.float32)
    with torch.no_grad():
        _ = experts_i4(x_large, idx_large, w_large)
    assert calls["int4"] == 2, "Batches above max_cuda_batch_tokens must use grouped PyTorch prefill"
    remove_hybrid_cpu_moe_patches(experts_i4)

    x_grad = x.float().detach().requires_grad_(True)
    y_grad = experts_i4(x_grad, idx, w)
    assert calls["int4"] == 2
    y_grad.sum().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all() and x_grad.grad.abs().sum() > 0

    experts_t = _build_gpu_experts("ternary", seed=63).eval()
    with torch.no_grad():
        fused_t = experts_t(x.float(), idx, w)
    assert calls["ternary"] == 1
    up_p, dn_p = experts_t.enable_scale_training()
    with torch.no_grad():
        fallback_t = experts_t(x.float(), idx, w)
    assert calls["ternary"] == 1, "FP32 trainable scales must not enter FP16 CUDA kernel"
    assert torch.allclose(fallback_t, fused_t, atol=2e-4, rtol=2e-4)
    experts_t(x.float(), idx, w).sum().backward()
    assert up_p.grad is not None and dn_p.grad is not None and up_p.grad.abs().sum() > 0

    experts_w4 = _build_gpu_experts("w4a8", seed=71).eval()
    with torch.no_grad():
        _ = experts_w4(x, idx, w)
    assert calls["int4"] == 3
    experts_w4.prefer_fp8_tc = True
    with torch.no_grad():
        _ = experts_w4(x, idx, w)
    assert calls["int4"] == 3, "W4A8 with prefer_fp8_tc=True must fall back due to FP8 vs INT8 semantics"

    experts_gelu = _build_gpu_experts("int4", seed=73).eval()
    experts_gelu._is_relu2 = False
    experts_gelu.act_fn = ACT2FN["gelu"]
    with torch.no_grad():
        _ = experts_gelu(x, idx, w)
    assert calls["int4"] == 3, "Unsupported GELU activation must fall back to PyTorch"

    cfg_g32 = _tiny_cfg()
    cfg_g32.hidden_size = 96
    experts_g32 = Int4NemotronHExperts(cfg_g32, group_size=64, storage_device=dev).eval()
    assert experts_g32.g_up == 32
    x96 = torch.zeros(4, 96, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        _ = experts_g32(x96, idx[:4], w[:4])
    assert calls["int4"] == 3, "Non-64 group size must fall back to PyTorch"


@needs_nvcc
@torch.no_grad()
def test_native_graph_replay_resets_state_between_prompts(monkeypatch) -> None:
    from test_fast_decode_and_hotswap import _build_fast_eligible_bf16_model
    from transformers import LogitsProcessorList

    from edama_studio.fast_decode import fast_generate, invalidate_static_runner

    monkeypatch.setenv("EDAMA_GPU_MOE_BACKEND", "cuda")
    monkeypatch.setenv("EDAMA_FAST_DECODE", "1")
    monkeypatch.setenv("EDAMA_CUDA_GRAPH", "1")
    model = _build_fast_eligible_bf16_model(297).to("cuda:0").eval()
    for i, block in enumerate(model.model.layers):
        if block.block_type == "moe":
            experts = _build_gpu_experts("int4", seed=80 + i, cfg=model.config)
            _, up_scale, _, down_scale = experts.matrices()
            up_scale.mul_(0.2)
            down_scale.mul_(0.2)
            block.mixer.experts = experts

    def decode(prompt, fast):
        scores_seen = []

        def record(input_ids, scores):
            scores_seen.append(scores.clone())
            token = 11 + input_ids.shape[1] - len(prompt)
            forced = torch.full_like(scores, -torch.inf)
            forced[:, token] = 0
            return forced

        inputs = torch.tensor([prompt], device="cuda:0")
        kwargs = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=True,
                      max_new_tokens=9, do_sample=False, eos_token_id=16, pad_token_id=0,
                      logits_processor=LogitsProcessorList([record]))
        out = fast_generate(model, model.generate, **kwargs) if fast else model.generate(**kwargs)
        assert out[0, len(prompt):].tolist() == [11, 12, 13, 14, 15, 16]
        assert len(scores_seen) == 6
        return torch.cat(scores_seen).float()

    prompt = [34, 47, 28, 94]
    try:
        ref = decode(prompt, False)
        first = decode(prompt, True)
        _, runner = model.model._edama_static_runner
        assert runner.graph_1 is not None
        assert torch.linalg.vector_norm(first - ref) < 0.03 * torch.linalg.vector_norm(ref)
        other = decode([61, 52, 24, 19, 18, 42, 21], True)
        assert not torch.equal(first, other)
        assert torch.equal(first, decode(prompt, True))
        assert model.model._edama_static_runner[1] is runner
    finally:
        invalidate_static_runner(model)


@needs_nvcc
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_router_keeps_fp32_logits_under_autocast(dtype: torch.dtype) -> None:
    kernel = load_native_cuda_moe()
    assert kernel is not None
    rng = torch.Generator(device="cuda").manual_seed(217)
    x = torch.randn(33, 128, device="cuda", dtype=dtype, generator=rng)
    weight = torch.randn(16, 128, device="cuda", dtype=torch.float32, generator=rng) * 0.1
    expected = cuda_topk_router(x, weight, None, 4, True, 1.0, kernel)
    with torch.autocast(device_type="cuda", dtype=dtype):
        actual = cuda_topk_router(x, weight, None, 4, True, 1.0, kernel)
    assert actual is not None and expected is not None
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(actual[0], expected[0])


@needs_nvcc
def test_boundary_rejection_and_companion_v300_ops() -> None:
    kern = load_native_cuda_moe()
    assert kern is not None
    dev = torch.device("cuda:0")
    torch.manual_seed(91)

    # CPU tensor or shape/dtype mismatch returns None without launching or faulting CUDA.
    experts = _build_gpu_experts("int4", seed=92)
    up_c, up_s, dn_c, dn_s = experts.matrices()
    x_cpu = torch.randn(2, experts.input_dim, dtype=torch.bfloat16)
    idx_gpu = torch.zeros((2, 3), device=dev, dtype=torch.int32)
    w_gpu = torch.ones((2, 3), device=dev, dtype=torch.float32)
    assert cuda_moe_int4_forward(x_cpu, idx_gpu, w_gpu, up_c, up_s, dn_c, dn_s, True, False, kern) is None
    assert cuda_moe_int4_forward(
        x_cpu.to(dev), idx_gpu, w_gpu[:, :2], up_c, up_s, dn_c, dn_s, True, False, kern
    ) is None
    assert cuda_moe_ternary_forward(
        x_cpu.to(dev), idx_gpu, w_gpu, up_c, up_s.float(), dn_c, dn_s.float(), True, kern
    ) is None

    # RMSNorm, Gated RMSNorm (strided 2D view + >65535 rows), ReLU2, ErrNorm, Epilogue, RankRecurrent.
    rn = NemotronHRMSNorm(128, eps=1e-5).to(device=dev, dtype=torch.bfloat16)
    x = torch.randn(4, 128, device=dev, dtype=torch.bfloat16)
    got_rn = cuda_rmsnorm_bf16(x, rn.weight, 1e-5, kern)
    assert got_rn is not None and torch.allclose(got_rn.float(), rn(x).float(), atol=1.6e-2, rtol=1.6e-2)
    assert cuda_rmsnorm_bf16(x, rn.weight[:64], 1e-5, kern) is None

    grn = NemotronHRMSNormGated(128, group_size=64, eps=1e-5).to(device=dev, dtype=torch.bfloat16)
    gate_big = torch.randn(4, 320, device=dev, dtype=torch.bfloat16)
    gate_view = gate_big[:, :128]
    got_grn = cuda_rmsnorm_gated_bf16(x, gate_view, grn.weight, 64, 1e-5, kern)
    assert got_grn is not None and torch.allclose(
        got_grn.float(), grn(x, gate_view).float(), atol=1.6e-2, rtol=1.6e-2
    )
    x_many = torch.randn(66000, 64, device=dev, dtype=torch.bfloat16)
    w_many = torch.ones(64, device=dev, dtype=torch.bfloat16)
    got_many = cuda_rmsnorm_gated_bf16(x_many, None, w_many, 32, 1e-5, kern)
    assert got_many is not None and got_many.shape == (66000, 64) and torch.isfinite(got_many).all()
    del x_many, got_many

    got_r2 = cuda_relu2_bf16(x, kern)
    assert got_r2 is not None and torch.equal(got_r2, F.relu(x).square())

    h0 = torch.randn_like(x)
    err_rn = NemotronHRMSNorm(128, eps=1e-5).to(device=dev, dtype=torch.bfloat16)
    escale = torch.tensor(0.4, device=dev, dtype=torch.float32)
    got_err = cuda_moe_err_norm_mod_bf16(x, h0, rn.weight, err_rn.weight, escale, 1e-5, 1e-5, kern)
    ref_err = rn(x) + escale.to(torch.bfloat16) * err_rn(x - h0)
    assert got_err is not None and torch.allclose(got_err.float(), ref_err.float(), atol=3.2e-2, rtol=3.2e-2)
    assert cuda_moe_err_norm_mod_bf16(x, h0[:2], rn.weight, err_rn.weight, escale, 1e-5, 1e-5, kern) is None

    sh_d = torch.randn_like(x)
    as_d = torch.randn_like(x)
    sgate = torch.tensor([0.3], device=dev, dtype=torch.float32)
    got_ep = cuda_moe_rec_epilogue_bf16(x, sh_d, as_d, sgate, 2.0, kern)
    ref_ep = x + torch.tanh(sgate).to(torch.bfloat16) * sh_d + as_d * 2.0
    assert got_ep is not None and torch.allclose(got_ep.float(), ref_ep.float(), atol=3.2e-2, rtol=3.2e-2)

    for rank in (32, 16):
        z = torch.randn(5, rank, device=dev, dtype=torch.bfloat16)
        nw0 = torch.ones(rank, device=dev, dtype=torch.bfloat16)
        pw0 = (torch.randn(rank, rank, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
        ptrs = (nw0.data_ptr(), pw0.data_ptr(), 0, 0, 0, 0, 0, 0)
        got_rr = cuda_rank_recurrent_bf16(z, ptrs, 1, 1e-5, kern)
        inv = torch.rsqrt(z.float().square().mean(-1, keepdim=True) + 1e-5)
        u_rr = F.silu((z.float() * inv).to(torch.bfloat16) * nw0)
        ref_rr = z + F.linear(u_rr, pw0)
        assert got_rr is not None and torch.allclose(got_rr.float(), ref_rr.float(), atol=3.2e-2, rtol=3.2e-2)

    # Top-k router, Mamba2 step, and GQA decode parity + malformed bias fail-closed check.
    r_cfg = NemotronHConfig(
        hidden_size=128, n_routed_experts=32, num_experts_per_tok=4,
        n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.0,
    )
    router = NemotronHTopkRouter(r_cfg).to(device=dev)
    nn.init.normal_(router.weight, 0.0, 0.05)
    xr = torch.randn(5, 128, device=dev, dtype=torch.bfloat16)
    _, ref_rw, ref_ri = router(xr)
    res_rt = cuda_topk_router(xr, router.weight, router.e_score_correction_bias, 4, True, 2.0, kern)
    assert res_rt is not None
    got_rw, got_ri = res_rt
    assert torch.equal(torch.sort(ref_ri, dim=-1)[0], torch.sort(got_ri.long(), dim=-1)[0])
    assert torch.allclose(torch.sort(ref_rw, dim=-1)[0], torch.sort(got_rw, dim=-1)[0], atol=1e-4, rtol=1e-4)
    assert cuda_topk_router(xr, router.weight, router.e_score_correction_bias.half(), 4, True, 2.0, kern) is None

    m_cfg = NemotronHConfig(
        hidden_size=128, mamba_num_heads=4, mamba_head_dim=32, n_groups=2,
        ssm_state_size=128, conv_kernel=4, use_conv_bias=True, mamba_hidden_act="silu",
        layers_block_type=["mamba"], num_hidden_layers=1,
    )
    mixer = NemotronHMamba2Mixer(m_cfg, layer_idx=0).to(device=dev, dtype=torch.bfloat16).eval()
    mixer.A_log.data = mixer.A_log.data.float()
    mixer.D.data = mixer.D.data.float()
    mixer.dt_bias.data = mixer.dt_bias.data.float()
    proj = torch.randn(1, 2, 128 + (128 + 2 * 2 * 128) + 4, device=dev, dtype=torch.bfloat16) * 0.2
    c_st = torch.zeros(1, 128 + 2 * 2 * 128, 4, device=dev, dtype=torch.bfloat16)
    r_st = torch.zeros(1, 4, 32, 128, device=dev, dtype=torch.float32)
    ym = cuda_mamba2_step_bf16(
        proj, c_st, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias,
        r_st, mixer.A_log, mixer.D, mixer.dt_bias, mixer.norm.weight,
        128, 640, 4, 32, 2, 128, mixer.norm.variance_epsilon, kern,
    )
    assert ym is not None and ym.shape == (1, 2, 128) and torch.isfinite(ym).all()

    k_cache = torch.randn((32, 2, 128), device=dev, dtype=torch.bfloat16)
    v_cache = torch.randn((32, 2, 128), device=dev, dtype=torch.bfloat16)
    cur_pos = torch.tensor([8], device=dev, dtype=torch.int32)
    qn = torch.randn((1, 1, 4 * 128), device=dev, dtype=torch.bfloat16)
    kn = torch.randn((1, 1, 2 * 128), device=dev, dtype=torch.bfloat16)
    vn = torch.randn((1, 1, 2 * 128), device=dev, dtype=torch.bfloat16)
    ya = cuda_gqa_decode_bf16(qn, kn, vn, k_cache, v_cache, cur_pos, 4, 2, 128, 32, 128**-0.5, 1, kern)
    assert ya is not None and ya.shape == (1, 1, 512) and int(cur_pos.item()) == 9
    assert cuda_gqa_decode_bf16(qn, kn, vn, k_cache, v_cache, cur_pos, 4, 0, 128, 32, 128**-0.5, 0, kern) is None

    assert torch.cuda.max_memory_allocated(dev) < 2 * (1024**3)
