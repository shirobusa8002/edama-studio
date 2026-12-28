from pathlib import Path
from types import SimpleNamespace

import pytest

from edama_studio import apple_hybrid as hybrid, gguf


@pytest.mark.parametrize("speed,selected", [(105, "metal"), (106, "cpu_gpu_ane")])
def test_auto_prefers_metal_within_noise(speed, selected):
    assert hybrid.select_mode({"metal": 100, "cpu_gpu_ane": speed}) == selected


def test_mode_validation(monkeypatch):
    hybrid.validate_options("standard", 4, True)
    monkeypatch.setattr(hybrid.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hybrid.platform, "machine", lambda: "arm64")
    for mode in hybrid.MODES:
        hybrid.validate_options(mode, 4, False)
    for invalid in (0, -1, 53, 2.5, True, "4"):
        with pytest.raises(ValueError):
            hybrid.validate_options("cpu_gpu", invalid, False)
    with pytest.raises(ValueError):
        hybrid.validate_options("auto", 4, True)
    with pytest.raises(ValueError):
        hybrid.validate_options("unknown", 4, False)


@pytest.mark.parametrize("supported", [True, False])
def test_auto_closes_each_candidate_and_reuses_compilation(tmp_path, monkeypatch, supported):
    (tmp_path / "llama-hybrid").touch()
    calls, active, stages = [], [], []

    def prepare(*args):
        calls.append("compile")
        if not supported:
            raise ValueError("unsupported")
        return tmp_path, 23

    class Worker:
        def __init__(self, binary, model, *, cpu_moe_layers, experts, **kwargs):
            assert not active
            active.append(self)
            self.kind = (cpu_moe_layers, experts is not None)
            assert binary.name == ("llama-hybrid" if experts else "llama-server")

        def benchmark(self):
            if self.kind == (4, False):
                raise RuntimeError("benchmark failed")
            return {(0, False): 32, (0, True): 35, (4, True): 38}[self.kind]

        def expert_stats(self):
            return {"predictions": 123, "loaded_layers": 23, "fallbacks": 0}

        def close(self):
            active.remove(self)

    monkeypatch.setattr(gguf, "GGUFServer", Worker)
    monkeypatch.setattr(hybrid, "prepare_experts", prepare)
    worker = hybrid.launch(tmp_path / "llama-server", tmp_path / "a.gguf", None,
                           "auto", 4, tmp_path, stages.append)
    assert calls == ["compile"]
    assert active == [worker]
    result = stages[-1]
    assert result["selected"] == ("cpu_gpu_ane" if supported else "metal")
    assert "cpu_gpu" in result["errors"]
    if not supported:
        assert result["errors"]["cpu_gpu_ane"] == "unsupported"
    worker.close()


def test_worker_env_and_cleanup(tmp_path, monkeypatch):
    runs = []
    proc = SimpleNamespace(poll=lambda: 0)
    monkeypatch.setenv("EDAMA_ANE_DIR", "/unexpected")
    monkeypatch.setattr(gguf.subprocess, "Popen", lambda args, **kw: runs.append((args, kw["env"])) or proc)
    monkeypatch.setattr(gguf.GGUFServer, "_wait_ready", lambda self: None)
    args = (tmp_path / "worker", tmp_path / "a.gguf")
    gguf.GGUFServer(*args, cpu_only=False, threads=None).close()
    assert "EDAMA_ANE_DIR" not in runs[0][1]
    worker = gguf.GGUFServer(*args, cpu_only=False, threads=2, cpu_moe_layers=4, experts=tmp_path)
    cmd, env = runs[1]
    assert cmd[cmd.index("--n-cpu-moe")+1] == "4"
    assert env["EDAMA_ANE_DIR"] == str(tmp_path)
    stats = Path(env["EDAMA_ANE_STATS"])
    stats.write_text('{"predictions": 23}')
    assert worker.expert_stats()["predictions"] == 23
    worker.close()
    assert not stats.exists()
