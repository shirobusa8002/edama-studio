from __future__ import annotations

import importlib.util
import json
import threading
import urllib.request

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import NemotronHForCausalLM
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMLP

from edama_studio.ane import AneBackend, _SharedExpert, _compile_shared_expert, check_ane_requirements
from edama_studio.runtime import RuntimeManager
from edama_studio.server import create_studio_server
from test_cpu_moe_kernel import _tiny_cfg
from test_routed_experts import _experts
from test_studio_server import _TinyTok


class _FakeCoreML:
    def __init__(self, up, down):
        self.up = up.weight.detach().float().cpu().numpy()
        self.down = down.weight.detach().float().cpu().numpy()
        self.fail = False

    def predict(self, inputs):
        if self.fail:
            raise RuntimeError("Core ML test failure")
        x = inputs["x"].reshape(1, -1).astype(np.float32)
        return {"output": ((np.maximum(x @ self.up.T, 0) ** 2) @ self.down.T).astype(np.float16)}


def _fake_compile(up, down, _path):
    return _FakeCoreML(up, down), "output"


def test_ane_rejects_macos_without_compute_plan(monkeypatch):
    monkeypatch.setattr("edama_studio.ane.platform.system", lambda: "Darwin")
    monkeypatch.setattr("edama_studio.ane.platform.machine", lambda: "arm64")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", lambda major, minor: (major, minor) < (14, 4))
    with pytest.raises(RuntimeError, match="14.4"):
        check_ane_requirements()


def test_ane_and_cpu_only_are_rejected_before_unloading(tmp_path):
    manager = RuntimeManager(tmp_path)
    current = nn.Linear(2, 2)
    manager.model = current
    manager.base_model_ref = current
    with pytest.raises(RuntimeError, match="CPU-only"):
        manager.load_model("any-model", cpu_only=True, use_ane=True)
    assert manager.model is current


def test_ane_fallback_preserves_training_hooks_and_changed_weights(monkeypatch):
    monkeypatch.setattr("edama_studio.ane._compile_shared_expert", _fake_compile)
    model = NemotronHForCausalLM(_tiny_cfg()).to(torch.bfloat16).eval()
    mod = model.model.layers[1].mixer.shared_experts
    backend = AneBackend()
    try:
        backend.install(model)
        x = torch.randn(1, 1, 128, dtype=torch.bfloat16)
        with torch.no_grad():
            reference = backend.layers[0].original(x)
            actual = mod(x)
            assert backend.predictions == 1
            assert torch.allclose(actual.float(), reference.float(), atol=1e-3, rtol=0.05)
            mod(torch.cat([x, x], dim=1))
            assert backend.fallback_calls == 1
            tiny = torch.full_like(x, 1e-6)
            assert torch.equal(mod(tiny), backend.layers[0].original(tiny))
            assert backend.fallback_calls == 2
            handle = mod.up_proj.register_forward_hook(lambda *_: None)
            mod(x)
            handle.remove()
            assert backend.fallback_calls == 3
            old = mod.up_proj
            mod.up_proj = nn.Linear(128, 128, bias=False).to(torch.bfloat16)
            mod(x)
            assert backend.status()["compatible_layers"] == 0
            mod.up_proj = old
            mod.up_proj.weight.add_(1)
            mod(x)
            assert backend.fallback_calls == 5
        x = x.requires_grad_()
        mod(x).sum().backward()
        assert x.grad is not None
        assert backend.predictions == 1
    finally:
        backend.close()
    assert "forward" not in mod.__dict__


def test_ane_prediction_error_disables_only_the_affected_layer(monkeypatch):
    monkeypatch.setattr("edama_studio.ane._compile_shared_expert", _fake_compile)
    model = NemotronHForCausalLM(_tiny_cfg()).eval()
    mod = model.model.layers[1].mixer.shared_experts
    backend = AneBackend()
    try:
        backend.install(model)
        layer = backend.layers[0]
        layer.model.fail = True
        with torch.no_grad():
            x = torch.randn(1, 1, 128)
            assert torch.equal(mod(x), layer.original(x))
        assert backend.status()["active_layers"] == 0
        assert backend.status()["failed_layers"] == 1
        assert "Core ML test failure" in backend.status()["last_error"]
    finally:
        backend.close()


def test_ane_falls_back_for_peft_adapters(monkeypatch):
    from peft import LoraConfig, get_peft_model

    monkeypatch.setattr("edama_studio.ane._compile_shared_expert", _fake_compile)
    model = NemotronHForCausalLM(_tiny_cfg()).eval()
    backend = AneBackend()
    try:
        backend.install(model)
        module = backend.layers[0].module
        adapted = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["up_proj", "down_proj"], task_type="CAUSAL_LM"))
        assert backend.status()["compatible_layers"] == 0
        with torch.no_grad():
            out = module(torch.randn(1, 1, 128))
        assert torch.isfinite(out).all()
        assert backend.predictions == 0
        assert backend.fallback_calls == 1
        adapted.unload()
        assert backend.status()["compatible_layers"] == 1
    finally:
        backend.close()


needs_ane = pytest.mark.skipif(
    not (torch.backends.mps.is_available() and torch.backends.mps.is_macos_or_newer(14, 4)
         and importlib.util.find_spec("coremltools") is not None),
    reason="needs Apple Silicon, macOS 14.4 or newer and coremltools",
)


@needs_ane
def test_real_coreml_plan_and_shared_expert_parity(tmp_path):
    cfg = _tiny_cfg()
    cfg.hidden_size = 2688
    torch.manual_seed(2)
    module = NemotronHMLP(cfg, intermediate_size=3712).to(device="mps", dtype=torch.bfloat16).eval()
    compiled, output = _compile_shared_expert(module.up_proj, module.down_proj, tmp_path / "expert.mlpackage")
    backend = AneBackend()
    try:
        layer = _SharedExpert(module, compiled, output, backend)
        with torch.no_grad():
            for scale in (0.05, 0.2, 1.0):
                x = torch.randn(1, 1, 2688, device="mps", dtype=torch.bfloat16) * scale
                expected = module(x).float()
                actual = layer.forward(x).float()
                assert torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected) < 0.015
        assert backend.predictions == 3
    finally:
        backend.close()


@needs_ane
def test_ane_model_load_and_http_generation(tmp_path, monkeypatch):
    monkeypatch.setattr("edama_studio.ane._compile_shared_expert", _fake_compile)
    tok = _TinyTok()
    cfg = _tiny_cfg()
    cfg.vocab_size = len(tok)
    model = NemotronHForCausalLM(cfg).to(torch.bfloat16).eval()
    model.model.layers[1].mixer.experts = _experts("ternary")
    path = tmp_path / "model"
    model.save_pretrained(path)
    (path / "ternary_quant_config.json").write_text(json.dumps({"group_size": 64, "values": [-1, 0, 1]}))
    monkeypatch.setattr("edama_studio.runtime.AutoTokenizer.from_pretrained", lambda *args, **kwargs: tok)
    manager = RuntimeManager(tmp_path / "work")
    server = create_studio_server(manager, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def post(route, body):
        url = f"http://127.0.0.1:{server.server_address[1]}{route}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=60).read())

    try:
        loaded = post("/api/load", {"model_id": str(path), "use_ane": True})
        assert loaded["ane"]["planned_ane_layers"] == 1
        reply = post("/v1/chat/completions", {"model": "edama-studio", "max_tokens": 4, "temperature": 0,
                                             "messages": [{"role": "user", "content": "こんにちは"}]})
        assert reply["usage"]["completion_tokens"] >= 1
        assert manager.get_status()["ane"]["predictions"] > 0
        post("/api/unload", {})
        assert not manager.get_status()["ane"]["enabled"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        manager.unload_model()
