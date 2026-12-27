from __future__ import annotations

import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from edama_studio import download_worker, downloads


def test_resolve_and_list_gguf(monkeypatch):
    assert downloads.resolve_repo('rp-ternary').startswith('StudioYebisu-ship-it/')
    for invalid in ('', '/tmp/model', 'foo', '../bad', 'https://example.com/a'):
        with pytest.raises(ValueError):
            downloads.resolve_repo(invalid)
    info = SimpleNamespace(siblings=[SimpleNamespace(rfilename='model-Q4.gguf', size=42),
                                     SimpleNamespace(rfilename='config.json', size=2)])
    monkeypatch.setattr(downloads, 'HfApi', lambda: SimpleNamespace(model_info=lambda *a, **kw: info))
    assert downloads.list_gguf('owner/model')['files'] == [{'name': 'model-Q4.gguf', 'size': 42}]


def test_worker_refuses_bulk_gguf_and_checks_exact_name(monkeypatch):
    info = SimpleNamespace(siblings=[SimpleNamespace(rfilename='one.gguf')], sha='abc')
    monkeypatch.setattr(download_worker, 'HfApi', lambda: SimpleNamespace(model_info=lambda *a, **kw: info))
    with pytest.raises(ValueError, match='選択'):
        download_worker.run('owner/model', None)
    with pytest.raises(ValueError, match='ありません'):
        download_worker.run('owner/model', '*.gguf')


def test_worker_checks_remaining_space(monkeypatch, tmp_path):
    info = SimpleNamespace(siblings=[SimpleNamespace(rfilename='config.json')], sha='abc')
    monkeypatch.setattr(download_worker, 'HfApi', lambda: SimpleNamespace(model_info=lambda *a, **kw: info))
    monkeypatch.setattr(download_worker, 'snapshot_download', lambda *a, **kw: [SimpleNamespace(file_size=20, will_download=True)])
    monkeypatch.setattr(download_worker, 'HF_HUB_CACHE', str(tmp_path))
    monkeypatch.setattr(download_worker.shutil, 'disk_usage', lambda p: SimpleNamespace(free=10))
    with pytest.raises(ValueError, match='空き容量'):
        download_worker.run('owner/model', None)


def wait_for(manager, expected):
    until = time.monotonic() + 10
    while time.monotonic() < until:
        state = manager.status()
        if state['status'] in expected:
            return state
        time.sleep(.02)
    pytest.fail(f'timed out: {manager.status()}')


def test_manager_tracks_completion_and_prevents_concurrent_download(monkeypatch):
    original = subprocess.Popen
    script = ("import time; print('EDAMA_DOWNLOAD {\"status\":\"downloading\",\"total_files\":2}', flush=True); "
              "time.sleep(.3); print('EDAMA_DOWNLOAD {\"status\":\"completed\",\"path\":\"/cache/model\"}', flush=True)")
    monkeypatch.setattr(downloads.subprocess, 'Popen', lambda *a, **kw: original([sys.executable, '-u', '-c', script], **kw))
    manager = downloads.DownloadManager()
    manager.start('owner/model')
    wait_for(manager, {'downloading'})
    with pytest.raises(RuntimeError):
        manager.start('owner/model')
    assert wait_for(manager, {'completed'})['path'] == '/cache/model'
    manager.shutdown()


def test_manager_cancels_worker_and_can_restart(monkeypatch):
    original = subprocess.Popen
    script = "import time; print('EDAMA_DOWNLOAD {\"status\":\"downloading\"}', flush=True); time.sleep(30)"
    monkeypatch.setattr(downloads.subprocess, 'Popen', lambda *a, **kw: original([sys.executable, '-u', '-c', script], **kw))
    manager = downloads.DownloadManager()
    manager.start('owner/model')
    wait_for(manager, {'downloading'})
    manager.cancel()
    wait_for(manager, {'cancelled'})
    manager.start('owner/another')
    manager.shutdown()
    wait_for(manager, {'cancelled'})
