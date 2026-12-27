from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from edama_ft.merge_lora_streaming import LoraSpec, merge_loras_streaming


def test_merging_two_adapters_adds_their_scaled_products(tmp_path: Path) -> None:
    torch.manual_seed(1)
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir()
    weight = torch.randn(48, 32)
    other = torch.randn(4, 4)
    save_file({"model.layers.0.up_proj.weight": weight, "model.norm.weight": other}, str(base / "model.safetensors"))
    index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in ("model.layers.0.up_proj.weight", "model.norm.weight")}}
    (base / "model.safetensors.index.json").write_text(json.dumps(index))
    (base / "config.json").write_text("{}")

    specs, delta = [], torch.zeros_like(weight)
    for i, (rank, alpha, scale) in enumerate(((4, 8, 1.0), (2, 2, 0.5))):
        adapter = tmp_path / f"lora{i}"
        adapter.mkdir()
        a, b = torch.randn(rank, 32), torch.randn(48, rank)
        prefix = "base_model.model.model.layers.0.up_proj"
        save_file({f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b}, str(adapter / "adapter_model.safetensors"))
        (adapter / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}))
        specs.append(LoraSpec(path=adapter, weight=scale))
        delta += scale * alpha / rank * (b @ a)

    report = merge_loras_streaming(str(base), specs, out, device="cpu")
    merged = load_file(str(out / "model.safetensors"))
    assert torch.allclose(merged["model.layers.0.up_proj.weight"], weight + delta, atol=1e-5)
    assert torch.equal(merged["model.norm.weight"], other)
    norms = json.dumps(report) if report else (out / "merge_report.json").read_text()
    assert f"{delta.norm().item():.2f}"[:4] in norms
