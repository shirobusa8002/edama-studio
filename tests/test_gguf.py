from types import SimpleNamespace

import pytest

from edama_studio import gguf
from edama_studio.runtime import RuntimeManager


def test_invalid_file_keeps_existing_connection(tmp_path):
    manager = RuntimeManager(tmp_path)
    manager.set_upstream_openai_url("http://127.0.0.1:8080")
    file = tmp_path / "invalid.gguf"
    file.write_bytes(b"html")
    with pytest.raises(ValueError, match="ヘッダー"):
        manager.load_model(str(file))
    assert manager.upstream_openai_url == "http://127.0.0.1:8080"


def test_local_gguf_lifecycle(tmp_path, monkeypatch):
    blob = tmp_path / "blob"
    blob.write_bytes(b"GGUF")
    file = tmp_path / "日本語 model.GGUF"
    file.symlink_to(blob)
    calls = []
    proc = SimpleNamespace(poll=lambda: None, terminate=lambda: calls.append("stop"), wait=lambda timeout: 0)

    def launch(args, **kwargs):
        calls.append(args)
        assert kwargs["env"]["LLAMA_API_KEY"]
        return proc

    monkeypatch.setattr(gguf, "executable", lambda: tmp_path / "llama-server")
    monkeypatch.setattr(gguf.subprocess, "Popen", launch)
    monkeypatch.setattr(gguf.GGUFServer, "_wait_ready", lambda self: None)
    manager = RuntimeManager(tmp_path)
    status = manager.load_model(str(file), cpu_only=True)
    assert status["upstream_provider"] == "gguf" and status["state"] == "ready"
    assert manager.resolved_model_dir == file.parent
    assert str(file) in calls[0] and "--offline" in calls[0] and "none" in calls[0]
    assert manager.gguf_server.key not in str(status)
    manager.set_upstream_openai_url("http://localhost:8080")
    assert calls[-1] == "stop" and manager.gguf_server is None
    assert manager.resolved_model_dir is None
    manager.load_model(str(file))
    assert manager.unload_model()["upstream_openai_url"] is None
    assert calls.count("stop") == 2


def test_failed_start_stops_child(tmp_path, monkeypatch):
    stopped = []
    proc = SimpleNamespace(poll=lambda: None, terminate=lambda: stopped.append(True), wait=lambda timeout: 0)
    monkeypatch.setattr(gguf.subprocess, "Popen", lambda *args, **kwargs: proc)

    def timeout(self):
        raise TimeoutError()

    monkeypatch.setattr(gguf.GGUFServer, "_wait_ready", timeout)
    with pytest.raises(TimeoutError):
        gguf.GGUFServer(tmp_path / "server", tmp_path / "a.gguf", cpu_only=False, threads=None)
    assert stopped == [True]
