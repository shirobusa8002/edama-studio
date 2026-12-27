"""The three quantized expert classes share one batched forward pass, which must match a dense reference."""

from __future__ import annotations

import gc

import pytest
import torch
from test_cpu_moe_kernel import _ref_int4, _ref_ternary, _tiny_cfg
from transformers import NemotronHForCausalLM

from edama_ft.compact_moe import Int4NemotronHExperts
from edama_ft.routed_experts import QuantizedExperts, pinned_empty
from edama_ft.ternary_moe import TernaryNemotronHExperts, solve_optimal_ternary_group64
from edama_ft.w4a8_moe import W4A8NemotronHExperts, solve_optimal_int4_group64
from edama_studio.cpu_moe import install_hybrid_cpu_moe_patches, load_native_cpu_moe

KINDS = {"ternary": TernaryNemotronHExperts, "int4": Int4NemotronHExperts, "w4a8": W4A8NemotronHExperts}
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _experts(kind: str, cfg=None, seed: int = 5, **kwargs) -> QuantizedExperts:
    cfg = cfg or _tiny_cfg()
    torch.manual_seed(seed)
    experts = KINDS[kind](cfg, storage_device="cpu", **kwargs)
    solve = solve_optimal_ternary_group64 if kind == "ternary" else solve_optimal_int4_group64
    codes_up, scales_up, codes_down, scales_down = experts.matrices()
    for codes, scales, rows, cols in (
        (codes_up, scales_up, cfg.moe_intermediate_size, cfg.hidden_size),
        (codes_down, scales_down, cfg.hidden_size, cfg.moe_intermediate_size),
    ):
        weight = torch.randn(cfg.n_routed_experts, rows, cols, dtype=torch.bfloat16) * 0.1
        packed, packed_scales, _ = solve(weight, group_size=64)
        codes.copy_(packed)
        scales.copy_(packed_scales)
    return experts


def _routes(tokens: int, seed: int = 9) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cfg = _tiny_cfg()
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, cfg.hidden_size, generator=gen)
    idx = torch.rand(tokens, cfg.n_routed_experts, generator=gen).topk(cfg.num_experts_per_tok, dim=-1).indices
    weights = torch.rand(tokens, cfg.num_experts_per_tok, generator=gen)
    return x, idx, weights


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tokens", [1, 2, 3, 40])
def test_forward_matches_dense_reference(kind: str, tokens: int) -> None:
    experts = _experts(kind)
    x, idx, weights = _routes(tokens)
    if tokens == 40:
        idx[3, 1], idx[7, 0] = -1, experts.num_experts  # unused slots must not contribute
    expected = _ref_ternary(experts, x, idx, weights) if kind == "ternary" else _ref_int4(experts, x, idx, weights, kind == "w4a8")
    result = experts(x, idx, weights)
    assert torch.allclose(result, expected, atol=1e-4, rtol=1e-4)
    experts.expert_chunk_size = 1
    assert torch.allclose(experts(x, idx, weights), result, atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_match_dense_autograd(kind: str) -> None:
    experts = _experts(kind)
    trained = experts.enable_scale_training() if kind == "ternary" else []
    x, idx, weights = _routes(40)
    probe = torch.randn_like(x)

    x_in = x.clone().requires_grad_(True)
    (experts(x_in, idx, weights) * probe).sum().backward()

    # Dense weights as a differentiable function of the scales. W4A8 passes gradients straight through its rounding.
    codes_up, scales_up, codes_down, scales_down = experts.matrices()
    refs = [s.detach().float().clone().requires_grad_(True) for s in (scales_up, scales_down)]
    dense = [
        experts.dequantize(codes, torch.ones_like(ref), torch.device("cpu"), torch.float32) * ref.repeat_interleave(64, dim=-1)
        for codes, ref in ((codes_up, refs[0]), (codes_down, refs[1]))
    ]
    x_ref = x.clone().requires_grad_(True)
    hidden = experts.act_fn(torch.einsum("tk,tnmk->tnm", x_ref, dense[0][idx]))
    out = (torch.einsum("tnm,tnkm->tnk", hidden, dense[1][idx]) * weights.unsqueeze(-1)).sum(1)
    (out * probe).sum().backward()

    assert torch.allclose(x_in.grad, x_ref.grad, atol=1e-4, rtol=1e-3)
    for param, ref in zip(trained, refs):
        assert torch.allclose(param.grad, ref.grad, atol=1e-4, rtol=1e-3)


@needs_gpu
@pytest.mark.parametrize("kind", KINDS)
def test_offloaded_model_gives_the_same_logits_on_cpu_and_gpu(kind: str) -> None:
    if load_native_cpu_moe() is None:
        pytest.skip("needs the native kernel")
    cfg = _tiny_cfg()
    cfg.n_group = 1
    torch.manual_seed(3)
    model = NemotronHForCausalLM(cfg).to("cuda:0", dtype=torch.bfloat16).eval()
    mixer = model.model.layers[1].mixer
    mixer.experts = _experts(kind, cfg, pin_memory=True)
    ids = torch.arange(20, device="cuda:0").unsqueeze(0)
    logits = {}
    with torch.no_grad():
        for side, limit in (("gpu", 0), ("cpu", 64)):
            info = install_hybrid_cpu_moe_patches(model, max_cpu_batch_tokens=limit)
            assert info["cpu_moe_layers"] == 1 and "forward" in mixer.__dict__
            logits[side] = [model(input_ids=ids[:, :n], use_cache=False).logits[0, -1].float() for n in (1, 20)]
            assert torch.equal(logits[side][1], model(input_ids=ids, use_cache=False).logits[0, -1].float())
    for on_gpu, on_cpu in zip(logits["gpu"], logits["cpu"]):
        assert torch.allclose(on_gpu, on_cpu, atol=0.05, rtol=0.05)


def test_patched_experts_leave_trained_scales_to_the_original_path() -> None:
    experts = _experts("ternary")
    x, idx, weights = _routes(4)
    expected = experts(x, idx, weights)
    install_hybrid_cpu_moe_patches(experts)
    assert torch.allclose(experts(x, idx, weights), expected, atol=1e-4, rtol=1e-4)
    assert not experts(x, idx[:, :0], weights[:, :0]).any()
    up_scales, _ = experts.enable_scale_training()  # FP32 now, which the native kernel would misread
    with torch.no_grad():
        assert torch.allclose(experts(x, idx, weights), expected, atol=1e-4, rtol=1e-4)
    experts(x, idx, weights).sum().backward()
    assert up_scales.grad.any()


@needs_gpu
def test_refused_registration_falls_back_to_the_pytorch_allocator(monkeypatch) -> None:
    class Refusing:
        @staticmethod
        def cudaHostRegister(_address: int, _size: int, _flags: int) -> int:
            return 2  # out of memory

        @staticmethod
        def cudaHostUnregister(_address: int) -> int:
            raise AssertionError("memory that was never registered must not be unregistered")

    monkeypatch.setattr(torch.cuda, "cudart", Refusing)
    buffer = pinned_empty((4, 8), torch.uint8)
    gc.collect()
    assert buffer.shape == (4, 8) and buffer.is_pinned()


@needs_gpu
def test_pinned_memory_is_exact_and_outlives_its_views_only() -> None:
    whole = pinned_empty((3, 1000, 7), torch.bfloat16)
    assert whole.is_pinned() and whole.shape == (3, 1000, 7) and not whole.any()
    assert whole.untyped_storage().nbytes() == 3 * 1000 * 7 * 2
    part = whole[1].fill_(2)
    del whole
    gc.collect()
    assert part.is_pinned() and bool((part.to("cuda:0", non_blocking=True) == 2).all())
