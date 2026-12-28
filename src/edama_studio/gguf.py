"""Manage one offline llama.cpp process for a local GGUF file."""
from __future__ import annotations

import http.client
import json
import tempfile
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time


def executable() -> Path:
    if getattr(sys, "frozen", False):
        binary = Path(sys.executable).parents[2] / "llama" / "llama-server"
    else:
        binary = Path(os.getenv("EDAMA_LLAMA_SERVER") or shutil.which("llama-server") or "")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError("llama-server がありません。GGUF 対応版アプリか EDAMA_LLAMA_SERVER を使用してください。")
    return binary.absolute()


def validate_file(value: str) -> Path:
    # Keep the snapshot filename (HF blob symlinks lose their extension when resolved).
    path = Path(value.strip()).expanduser().absolute()
    if path.suffix.lower() != ".gguf" or not path.is_file():
        raise ValueError("読み込む .gguf ファイルを選択してください。")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("GGUF ヘッダーを確認できません。ダウンロードを確認してください。")
    return path


class GGUFServer:
    def __init__(self, binary: Path, model: Path, *, cpu_only: bool, threads: int | None,
                 cpu_moe_layers: int = 0, experts: Path | None = None):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.key = secrets.token_urlsafe(32)
        args = [str(binary), "-m", str(model), "--alias", "edama-gguf",
                "--host", "127.0.0.1", "--port", str(self.port), "--offline", "--no-webui",
                "-c", "8192", "-np", "1", "--no-context-shift"]
        if cpu_only:
            args += ["-ngl", "0", "--device", "none"]
        if threads and int(threads) > 0:
            args += ["-t", str(int(threads))]
        if cpu_moe_layers:
            args += ["--n-cpu-moe", str(cpu_moe_layers)]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "EDAMA_ANE_"))}
        self._stats = None
        if experts is not None:
            self._stats = tempfile.TemporaryDirectory(prefix="edama-gguf-")
            env["EDAMA_ANE_DIR"] = str(experts.absolute())
            env["EDAMA_ANE_STATS"] = str(Path(self._stats.name) / "stats.json")
        env["LLAMA_API_KEY"] = self.key
        self.process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL)
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _wait_ready(self):
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("GGUF の読み込みに失敗しました。モデル形式・空きメモリ・エンジンログを確認してください。")
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1)
            try:
                conn.request("GET", "/health", headers={"Authorization": "Bearer " + self.key})
                if conn.getresponse().status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(0.2)
        raise TimeoutError("GGUF の読み込みがタイムアウトしました。")

    def expert_stats(self) -> dict:
        if self._stats is None:
            return {}
        try:
            return json.loads((Path(self._stats.name) / "stats.json").read_text())
        except (OSError, ValueError):
            return {}

    def benchmark(self) -> float:
        """Warm the decode graph, then measure the same non-streaming workload twice."""
        samples = []
        for count in (4, 24, 24):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
            try:
                body = {"prompt": "海辺の町に朝が来た。", "n_predict": count, "temperature": 0,
                        "ignore_eos": True, "cache_prompt": False, "stream": False}
                conn.request("POST", "/completion", json.dumps(body),
                             {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"GGUF 速度測定失敗 (HTTP {response.status})")
                timings = json.load(response)["timings"]
                if timings["predicted_n"] != count or timings["predicted_ms"] <= 0:
                    raise RuntimeError("計測用の生成が完了しませんでした。")
                if count == 24:
                    samples.append(timings["predicted_ms"])
            finally:
                conn.close()
        return round(48000 / sum(samples), 2)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self._stats is not None:
            self._stats.cleanup()
            self._stats = None
