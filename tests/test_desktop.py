from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "posix", reason="desktop process group uses POSIX")
def test_desktop_engine_starts_on_private_port_and_rejects_cross_origin(tmp_path):
    root = Path(__file__).resolve().parents[1]
    ready = tmp_path / "ready.json"
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    proc = subprocess.Popen(
        [sys.executable, "-u", str(root / "macos" / "engine_entry.py"), "--ready-file", str(ready),
         "--work-dir", str(tmp_path / "work"), "--parent-pid", str(os.getpid())],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert ready.is_file(), f"desktop server did not start (exit={proc.poll()})"
        info = json.loads(ready.read_text())
        assert info["pid"] == proc.pid
        port = info["port"]
        assert port > 0
        base = f"http://127.0.0.1:{port}"
        assert json.load(urllib.request.urlopen(base + "/api/status"))["state"] == "unloaded"
        assert b"Edama Studio" in urllib.request.urlopen(base + "/").read()
        for headers in ({"Origin": "https://example.org"}, {"Origin": "http://localhost.example.org"},
                        {"Host": f"evil.example:{port}"}):
            req = urllib.request.Request(base + "/api/status", headers=headers)
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(req)
            assert err.value.code == 403
        req = urllib.request.Request(base + "/api/status", headers={"Origin": base})
        with urllib.request.urlopen(req) as resp:
            assert resp.headers["Access-Control-Allow-Origin"] == base
        req = urllib.request.Request(base + "/api/status", headers={"Origin": "http://localhost:3000"})
        with urllib.request.urlopen(req) as resp:
            assert resp.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
        req = urllib.request.Request(base + "/api/abort", data=b"{}", headers={"Origin": "https://example.org"})
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req)
        assert err.value.code == 403
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    assert proc.returncode == 0
    assert not ready.exists()


@pytest.mark.skipif(os.name != "posix", reason="desktop process group uses POSIX")
def test_desktop_engine_exits_when_its_parent_disappears(tmp_path):
    root = Path(__file__).resolve().parents[1]
    ready = tmp_path / "ready.json"
    script = """
import os, subprocess, sys, time
from pathlib import Path
entry, ready, work = sys.argv[1:]
child = subprocess.Popen([sys.executable, '-u', entry, '--ready-file', ready,
                          '--work-dir', work, '--parent-pid', str(os.getpid())],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
deadline = time.monotonic() + 30
while not Path(ready).exists() and child.poll() is None and time.monotonic() < deadline:
    time.sleep(.1)
if not Path(ready).exists():
    raise SystemExit(1)
"""
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    supervisor = subprocess.run(
        [sys.executable, "-c", script, str(root / "macos" / "engine_entry.py"), str(ready), str(tmp_path / "work")],
        env=env, capture_output=True, timeout=35,
    )
    assert supervisor.returncode == 0, supervisor.stderr.decode()
    pid = json.loads(ready.read_text())["pid"]
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True)
            if status.returncode != 0 or status.stdout.strip().startswith("Z"):
                break
            time.sleep(0.1)
        else:
            pytest.fail("desktop engine stayed running after its parent exited")
    finally:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
