"""Exercise a built app's isolated engine with a small generated model.

Run with the build environment's Python; the engine itself runs with an empty HOME
and without PYTHONPATH, VIRTUAL_ENV, the project checkout, or network access.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
import urllib.error
import urllib.parse
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import NemotronHConfig, NemotronHForCausalLM, PreTrainedTokenizerFast
from edama_ft.ternary_moe import TernaryNemotronHExperts


def create_model(path: Path, *, ane: bool) -> None:
    hidden = 2688 if ane else 128
    blocks = ["attention", "moe"] if ane else ["mamba", "moe", "attention"]
    cfg = NemotronHConfig(
        vocab_size=128, hidden_size=hidden, intermediate_size=256,
        num_hidden_layers=len(blocks), layers_block_type=blocks,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        mamba_num_heads=4, mamba_head_dim=64, n_groups=2, ssm_state_size=16,
        expand=2, chunk_size=16, n_routed_experts=2, num_experts_per_tok=1,
        moe_intermediate_size=64, moe_shared_expert_intermediate_size=3712 if ane else 128,
        n_shared_experts=1, mlp_hidden_act="relu2", experts_implementation="eager",
    )
    model = NemotronHForCausalLM(cfg).to(torch.bfloat16).eval()
    layer = blocks.index("moe")
    experts = TernaryNemotronHExperts(cfg, storage_device="cpu")
    for tensor in experts.matrices():
        tensor.zero_()
    model.model.layers[layer].mixer.experts = experts
    with torch.no_grad():
        model.lm_head.weight.zero_()
    model.save_pretrained(path)
    (path / "ternary_quant_config.json").write_text(json.dumps({"group_size": 64, "values": [-1, 0, 1]}))
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "hello": 3, "world": 4,
             "<|im_start|>": 5, "<|im_end|>": 6, "<think>": 7, "</think>": 8}
    for i in range(len(vocab), 128):
        vocab[f"tok{i}"] = i
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
    ).save_pretrained(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("app", type=Path, help="Path to Edama Studio.app")
    parser.add_argument("--ane", action="store_true", help="Also exercise Core ML/ANE with a larger shared expert")
    parser.add_argument("--training", action="store_true", help="Also run one Looped LoRA training step")
    parser.add_argument("--gguf", type=Path, help="Also load a local GGUF with bundled llama.cpp")
    parser.add_argument("--hybrid", action="store_true", help="Test all four Apple modes with an Edama GGUF")
    args = parser.parse_args()
    if args.hybrid and not args.gguf:
        parser.error("--hybrid requires --gguf")
    if args.gguf and (args.ane or args.training):
        parser.error("Run --gguf separately from --ane and --training")
    if args.ane and args.training:
        parser.error("Run --ane and --training separately to verify both shutdown paths")
    engine = (args.app / "Contents/Resources/engine/edama-engine/edama-engine").resolve()
    if not engine.is_file():
        parser.error(f"engine not found: {engine}")
    with tempfile.TemporaryDirectory(prefix="edama-app-smoke-") as directory:
        temp = Path(directory)
        model = temp / "model"
        model.mkdir()
        create_model(model, ane=args.ane)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        (temp / "tmp").mkdir()
        env.update(HOME=str(temp), TMPDIR=str(temp / "tmp"), PATH="/usr/bin:/bin", HF_HUB_OFFLINE="1")
        with (temp / "engine.log").open("w+") as log:
            proc = subprocess.Popen(
                [str(engine), "--ready-file", str(temp / "ready.json"), "--work-dir", str(temp / "work"),
                 "--parent-pid", str(os.getpid())],
                cwd=temp, env=env, stdout=log, stderr=log,
            )
            try:
                deadline = time.monotonic() + 90
                while not (temp / "ready.json").is_file() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.1)
                if not (temp / "ready.json").is_file():
                    raise RuntimeError(f"Engine did not start (exit={proc.poll()})")
                info = json.loads((temp / "ready.json").read_text())
                base = f"http://127.0.0.1:{info['port']}"

                def post(route, body):
                    request = urllib.request.Request(base + route, data=json.dumps(body).encode(),
                                                     headers={"Content-Type": "application/json"})
                    return json.load(urllib.request.urlopen(request, timeout=600))

                assert b"Edama Studio" in urllib.request.urlopen(base + "/").read()
                status = post("/api/load", {"model_id": str(model), "use_ane": args.ane})
                assert status["compute_device"] == "mps"
                assert status["hybrid_engine"]["gpu_moe_layers"] == 1
                assert status["hybrid_engine"]["gpu_backend"] == "mps_pytorch"
                assert "prebuilt/edama_cpu_moe_macos_arm64.dylib" in status["hybrid_engine"]["kernel_path"]
                if args.ane:
                    assert status["ane"]["planned_ane_layers"] == 1
                reply = post("/v1/chat/completions", {"model": "edama-studio", "max_tokens": 4,
                             "temperature": 0, "messages": [{"role": "user", "content": "hello world"}]})
                assert reply["usage"]["completion_tokens"] > 0
                status = json.load(urllib.request.urlopen(base + "/api/status"))
                if args.ane:
                    assert status["ane"]["predictions"] > 0 and status["ane"]["failed_layers"] == 0
                if not args.ane:
                    post("/api/unload", {})
                if args.gguf:
                    local = {"model_id": str(args.gguf.absolute())}
                    if args.hybrid:
                        result = post("/api/load", {**local, "apple_mode": "auto"})["apple_hybrid"]
                        print("Auto:", result)
                        assert set(result["scores"]) == {"metal", "cpu_gpu", "gpu_ane", "cpu_gpu_ane"}
                        assert result["selected"] in result["scores"]
                        compiled = list((temp / "work" / "apple-hybrid-cache").glob("*/*.mlmodelc"))
                        stamps = [p.stat().st_mtime_ns for p in compiled]
                        local.update(apple_mode="cpu_gpu_ane", apple_cpu_layers=4)
                    status = post("/api/load", local)
                    if args.hybrid:
                        assert status["apple_hybrid"]["cpu_moe_prefix"] == 4
                        assert compiled and stamps == [p.stat().st_mtime_ns for p in compiled]
                    assert status["upstream_provider"] == "gguf" and status["state"] == "ready"
                    endpoint = status["upstream_openai_url"]
                    try:
                        urllib.request.urlopen(endpoint + "/v1/chat/completions", data=b"{}", timeout=3)
                    except urllib.error.HTTPError as exc:
                        assert exc.code == 401, exc
                    else:
                        raise AssertionError("The internal GGUF endpoint must require authentication")
                    chat = {"messages": [{"role": "user", "content": "こんにちは"}],
                            "max_tokens": 64, "temperature": 0, "enable_thinking": False}
                    reply = post("/v1/chat/completions", {"model": "edama-studio", **chat})
                    assert reply["usage"]["completion_tokens"] > 0, reply
                    for route, body in (("/api/rp/chat", chat),
                                        ("/api/novel/write", {"prompt": "海の朝を一文で描いて。", "max_tokens": 64})):
                        request = urllib.request.Request(base + route, data=json.dumps(body).encode(),
                                                         headers={"Content-Type": "application/json"})
                        with urllib.request.urlopen(request, timeout=180) as response:
                            events = [json.loads(line[5:]) for line in response if line.startswith(b"data:")]
                        assert events[-1]["type"] == "done" and events[-1]["content"].strip(), events
                        print(route, events[-1]["content"][:60], events[-1]["stats"]["decode_tok_per_s"], "tok/s")
                    if args.hybrid:
                        metrics = json.load(urllib.request.urlopen(base + "/api/status"))["apple_hybrid"]
                        print("Hybrid:", metrics)
                        assert metrics["predictions"] > 0 and metrics["fallbacks"] == 0
                        assert metrics["loaded_layers"] == metrics["planned_layers"] == len(compiled)
                        events_enabled = env.get("EDAMA_METAL_EVENTS") != "0" and "GGML_METAL_SHARED_BUFFERS_DISABLE" not in env
                        expected_handoffs = metrics["predictions"] if events_enabled else 0
                        assert metrics["metal_handoffs"] == expected_handoffs, metrics
                    unloaded = post("/api/unload", {})
                    assert unloaded["upstream_openai_url"] is None and not unloaded["apple_hybrid"]
                    with socket.socket() as probe:
                        assert probe.connect_ex(("127.0.0.1", urllib.parse.urlsplit(endpoint).port)) != 0
                    print("OK: standalone GGUF generation and unload")
                if args.training:
                    char = temp / "work" / "characters" / "smoke"
                    char.mkdir(parents=True)
                    sample = {"sample_id": "sample", "source": "smoke", "domain": "rp",
                              "turns": [{"role": "user", "content": "hello"},
                                        {"role": "assistant", "content": "world"}]}
                    for name in ("char_train.jsonl", "char_val.jsonl"):
                        (char / name).write_text(json.dumps(sample) + "\n")
                    post("/api/characters/train-lora", {"slug": "smoke", "lora_loops": 3, "max_steps": 1})
                    deadline = time.monotonic() + 120
                    while time.monotonic() < deadline:
                        jobs = json.load(urllib.request.urlopen(base + "/api/jobs"))["jobs"]
                        if jobs and jobs[0]["status"] != "running":
                            break
                        time.sleep(0.2)
                    assert jobs and jobs[0]["status"] == "completed", jobs
                    assert (char / "lora" / "last_checkpoint" / "trainer_state.pt").is_file()
                    print("OK: standalone Looped LoRA training")
                print(f"OK: standalone MPS generation{' and Core ML/ANE' if args.ane else ''}")
            except BaseException:
                log.flush()
                print((temp / "engine.log").read_text(errors="replace")[-12000:])
                raise
            finally:
                if proc.poll() is None:
                    if os.getpgid(proc.pid) == proc.pid:
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                proc.wait(timeout=20)
            if args.ane:
                assert proc.returncode == 0, f"Engine did not shut down cleanly: {proc.returncode}"
                assert not list((temp / "tmp").glob("edama-ane-*")), "ANE temporary files survived shutdown"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
