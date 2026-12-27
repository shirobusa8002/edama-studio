from __future__ import annotations

import json
import threading
import urllib.request
from dataclasses import replace

import pytest
import torch
from transformers import NemotronHForCausalLM

from edama_ft.engram import EdamaEngramSidecar
from edama_ft.collator import EncodedSample
from edama_ft.schema import EngramHyperConfig, LoraTrainConfig
from edama_ft.train_lora import train_lora
from edama_studio.runtime import RuntimeManager, _compute_device
from edama_ft.compact_moe import _mps_budget_gib
from edama_studio.server import create_studio_server
from test_cpu_moe_kernel import _tiny_cfg
from test_routed_experts import _experts
from test_studio_server import _TinyTok


def test_device_selection_respects_cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", lambda *_: True)
    assert _compute_device().type == "mps"
    assert _compute_device(cpu_only=True).type == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_macos_or_newer", lambda *_: False)
    assert _compute_device().type == "cpu"


def test_mps_budget_respects_recommended_memory_and_existing_allocations(monkeypatch):
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 10 * 1024**3)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 2 * 1024**3)
    assert _mps_budget_gib(None) == 8
    assert _mps_budget_gib(4) == 4
    assert _mps_budget_gib(20) == 8
    assert _mps_budget_gib(0) == 0


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and torch.backends.mps.is_macos_or_newer(14, 0)),
    reason="needs macOS 14 or newer with MPS",
)
@pytest.mark.parametrize("offload", [True, False])
def test_mps_load_engram_and_http_generation(tmp_path, monkeypatch, offload):
    tok = _TinyTok()
    cfg = _tiny_cfg()
    cfg.vocab_size = len(tok)
    model = NemotronHForCausalLM(cfg).to(torch.bfloat16).eval()
    model.model.layers[1].mixer.experts = _experts("ternary")
    model_dir = tmp_path / "model"
    model.save_pretrained(model_dir)
    (model_dir / "ternary_quant_config.json").write_text(json.dumps({"group_size": 64, "values": [-1, 0, 1]}))

    ecfg = EngramHyperConfig(
        tokenizer_name_or_path="tiny", layer_ids=(1,), hidden_size=128, max_ngram_size=3,
        n_embed_per_ngram=16, n_head_per_ngram=4, engram_vocab_size=(128, 128),
        kernel_size=4, pad_id=0, vocab_size=len(tok),
    )
    sidecar = EdamaEngramSidecar.from_tokenizer(ecfg, tokenizer=tok)
    engram_dir = tmp_path / "engram"
    sidecar.save_pretrained(engram_dir, dtype=torch.bfloat16)
    monkeypatch.setattr("edama_studio.runtime.AutoTokenizer.from_pretrained", lambda *args, **kwargs: tok)

    mgr = RuntimeManager(tmp_path / "work")
    srv = create_studio_server(mgr, host="127.0.0.1", port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path, body):
        req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=60).read().decode()

    try:
        status = json.loads(post("/api/load", {"model_id": str(model_dir), "engram_path": str(engram_dir), "engram_cpu_offload": offload}))
        assert status["compute_device"] == "mps"
        assert status["gpu"]["backend"] == "mps"
        assert status["hybrid_engine"]["gpu_moe_layers"] == 1
        assert status["hybrid_engine"]["gpu_backend"] == "mps_pytorch"
        assert next(iter(mgr.sidecar.layers.values())).key_proj.weight.device.type == "mps"
        request = {"model": "edama-studio", "max_tokens": 4, "temperature": 0, "messages": [{"role": "user", "content": "あいう"}]}
        response = json.loads(post("/v1/chat/completions", request))
        assert response["usage"]["completion_tokens"] >= 1
        rng_state = torch.mps.get_rng_state().clone()
        stream = post("/v1/chat/completions", {**request, "stream": True, "temperature": 0.8, "seed": 42})
        assert "data: [DONE]" in stream
        assert torch.equal(rng_state, torch.mps.get_rng_state())
        if not offload:
            edit = json.loads(post("/api/rp/engram-edit", {
                "base_engram_dir": str(engram_dir), "output_name": "edited", "steps": 1,
                "lore_data": {"edits": [{"system": "私", "prompt": "口癖", "answer": "東京"}],
                              "eval_paraphrases": [{"system": "私", "prompt": "口癖", "answer": "東京"}],
                              "unrelated_controls": [{"system": "一般", "prompt": "日本", "answer": "東京"}]},
            }))
            assert "best_step" in edit["report"]
            mgr.unload_model()
            mgr.cpu_only = True
            status = json.loads(post("/api/load", {"model_id": str(model_dir), "cpu_only": False}))
            assert status["compute_device"] == "cpu"
            assert status["layer_map"][0]["placement"] == "cpu"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)
        mgr.unload_model()


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and torch.backends.mps.is_macos_or_newer(14, 0)),
    reason="needs macOS 14 or newer with MPS",
)
def test_mps_lora_training_and_resume(tmp_path, monkeypatch):
    tok = _TinyTok()
    cfg = _tiny_cfg()
    cfg.vocab_size = len(tok)
    model = NemotronHForCausalLM(cfg).to(torch.bfloat16).eval()
    model.model.layers[1].mixer.experts = _experts("ternary")
    model_dir = tmp_path / "model"
    model.save_pretrained(model_dir)
    (model_dir / "ternary_quant_config.json").write_text(json.dumps({"group_size": 64, "values": [-1, 0, 1]}))
    monkeypatch.setattr("edama_ft.train_lora.AutoTokenizer.from_pretrained", lambda *args, **kwargs: tok)
    sample = EncodedSample(input_ids=[8, 9, 10, 11, 12, 13], labels=[-100, -100, 10, 11, 12, 13])
    monkeypatch.setattr("edama_ft.train_lora._encode_dataset", lambda *args, **kwargs: [sample])
    config = LoraTrainConfig(
        base_model=str(model_dir), output_dir=str(tmp_path / "lora"), train_file="train", val_file="val",
        lora_r=4, lora_alpha=8, lora_loops=3, target_modules=("q_proj", "v_proj"),
        per_device_batch_size=1, grad_accum_steps=1, max_steps=1, eval_every_steps=1,
        max_eval_batches=1, pad_to_multiple_of=1,
    )
    train_lora(config)
    assert (tmp_path / "lora" / "last_checkpoint" / "trainer_state.pt").is_file()
    train_lora(replace(config, max_steps=2), resume=True)
    saved = torch.load(tmp_path / "lora" / "last_checkpoint" / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert saved["opt_step"] == 2
    assert saved["mps_rng_state"] is not None


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and torch.backends.mps.is_macos_or_newer(14, 0)),
    reason="needs macOS 14 or newer with MPS",
)
@pytest.mark.parametrize("kind", ["ternary", "int4", "w4a8"])
@pytest.mark.parametrize("tokens", [1, 3, 24])
def test_mps_quantized_experts_match_cpu(kind, tokens):
    from test_routed_experts import _routes

    experts = _experts(kind).eval()
    x, indices, weights = _routes(tokens)
    x, weights = x.to(torch.bfloat16), weights.to(torch.bfloat16)
    if tokens > 1:
        indices[0, 0] = -1
        indices[1, 1] = experts.num_experts
    with torch.no_grad():
        expected = experts(x, indices, weights).float()
        experts.to('mps')
        actual = experts(x.to('mps'), indices.to('mps'), weights.to('mps')).float().cpu()
    torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.05)


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and torch.backends.mps.is_macos_or_newer(14, 0)),
    reason="needs macOS 14 or newer with MPS",
)
def test_mps_mixed_expert_placement_generates(tmp_path, monkeypatch):
    from edama_ft.compact_moe import _estimate_non_expert_bytes
    from edama_ft.ternary_moe import _estimate_per_ternary_moe_bytes

    cfg = _tiny_cfg()
    cfg.layers_block_type = ["full_attention", "moe", "moe"]
    cfg.num_hidden_layers = len(cfg.layers_block_type)
    tok = _TinyTok()
    cfg.vocab_size = len(tok)
    source = NemotronHForCausalLM(cfg).to(torch.bfloat16).eval()
    for index in (1, 2):
        source.model.layers[index].mixer.experts = _experts('ternary', cfg, seed=index)
    model_dir = tmp_path / 'mixed'
    source.save_pretrained(model_dir)
    (model_dir / 'ternary_quant_config.json').write_text(json.dumps({'group_size': 64, 'values': [-1, 0, 1]}))
    with torch.device('meta'):
        skeleton = NemotronHForCausalLM(cfg)
    budget = (_estimate_non_expert_bytes(skeleton) + 1.5 * _estimate_per_ternary_moe_bytes(cfg)) / 1024**3
    monkeypatch.setattr('edama_studio.runtime.AutoTokenizer.from_pretrained', lambda *args, **kwargs: tok)
    manager = RuntimeManager(tmp_path / 'work')
    try:
        status = manager.load_model(str(model_dir), vram_budget_gib=budget, headroom_gib=0)
        assert status['hybrid_engine']['gpu_moe_layers'] == 1
        assert status['hybrid_engine']['cpu_moe_layers'] == 1
        assert manager.model.model.layers[1].mixer.experts.matrices()[0].device.type == 'mps'
        assert manager.model.model.layers[2].mixer.experts.matrices()[0].device.type == 'cpu'
        with torch.no_grad():
            output = manager.model.generate(input_ids=torch.tensor([[1, 2, 3]], device='mps'), max_new_tokens=3, do_sample=False)
        assert output.shape[-1] == 6
    finally:
        manager.unload_model()
