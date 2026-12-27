"""The streaming loaders must put every tensor of a checkpoint where the model expects it, on the CPU and on the GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from test_cpu_moe_kernel import _tiny_cfg
from test_routed_experts import _experts
from transformers import NemotronHForCausalLM

from edama_ft.compact_moe import load_compact_edama_model
from edama_ft.ternary_moe import load_ternary_edama_model
from edama_ft.w4a8_moe import load_w4a8_edama_model

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
needs_mps = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and torch.backends.mps.is_macos_or_newer(14, 0)),
    reason="needs macOS 14 or newer with MPS",
)
# A budget of 0 keeps the experts in pinned RAM, 0.9 GiB is enough for all of them.
PLACEMENTS = {
    "cpu": {"compute_device": "cpu"},
    "ram": {"compute_device": "cuda:0", "vram_budget_gib": 0.0},
    "gpu": {"compute_device": "cuda:0", "vram_budget_gib": 0.9},
    "mps": {"compute_device": "mps"},
    "mps_ram": {"compute_device": "mps", "vram_budget_gib": 0.0},
}
PLACEMENT = pytest.mark.parametrize("place", ["cpu", pytest.param("ram", marks=needs_gpu), pytest.param("gpu", marks=needs_gpu), pytest.param("mps", marks=needs_mps), pytest.param("mps_ram", marks=needs_mps)])
MOE_LAYER = 1


def _tiny_model() -> NemotronHForCausalLM:
    torch.manual_seed(2)
    return NemotronHForCausalLM(_tiny_cfg()).to(torch.bfloat16).eval()


def _experts_of(model, place: str):
    experts = model.model.layers[MOE_LAYER].mixer.experts
    codes = experts.matrices()[0]
    assert (codes.device.type, codes.is_pinned()) == {"cpu": ("cpu", False), "ram": ("cpu", True), "gpu": ("cuda", False), "mps": ("mps", False), "mps_ram": ("cpu", False)}[place]
    return experts


def _logits(model) -> torch.Tensor:
    ids = torch.arange(24, device=model.device).unsqueeze(0)
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits.float().cpu()


@PLACEMENT
def test_bf16_checkpoint_is_quantized_while_it_streams(tmp_path: Path, place: str) -> None:
    source = _tiny_model()
    source.save_pretrained(tmp_path, max_shard_size="300KB")
    assert len(list(tmp_path.glob("*.safetensors"))) > 1
    loaded = load_compact_edama_model(str(tmp_path), **PLACEMENTS[place])
    _experts_of(loaded, place)
    originals = source.state_dict()
    for name, value in loaded.state_dict().items():
        if ".experts." not in name:
            assert torch.equal(value.cpu(), originals[name].to(value.dtype)), name
    assert torch.nn.functional.cosine_similarity(_logits(loaded), _logits(source), dim=-1).min() > 0.99


@PLACEMENT
@pytest.mark.parametrize("kind", ["ternary", "w4a8"])
def test_quantized_checkpoint_round_trip(tmp_path: Path, kind: str, place: str) -> None:
    source = _tiny_model()
    source.model.layers[MOE_LAYER].mixer.experts = _experts(kind)
    source.save_pretrained(tmp_path, max_shard_size="300KB")
    config = {"group_size": 64, "values": [-1, 0, 1]} if kind == "ternary" else {"weight_bits": 4, "activation_bits": 8}
    (tmp_path / f"{kind}_quant_config.json").write_text(json.dumps(config))
    load = load_ternary_edama_model if kind == "ternary" else load_w4a8_edama_model
    loaded = load(str(tmp_path), **PLACEMENTS[place])
    for ours, theirs in zip(_experts_of(loaded, place).matrices(), source.model.layers[MOE_LAYER].mixer.experts.matrices()):
        assert torch.equal(ours.cpu(), theirs)
    assert torch.allclose(_logits(loaded), _logits(source), atol=0.05, rtol=0.05)
