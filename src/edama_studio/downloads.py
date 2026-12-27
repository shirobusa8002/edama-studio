"""Manage a single independently cancellable model download."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from typing import Any

from huggingface_hub import HfApi
from huggingface_hub.utils import validate_repo_id
from edama_studio.presets import get_preset


def resolve_repo(value: str) -> str:
    value = value.strip()
    preset = get_preset(value)
    repo = preset.hf_repo_id if preset else value
    try:
        validate_repo_id(repo)
        if '/' not in repo:
            raise ValueError()
    except Exception as exc:
        raise ValueError('Hugging Face のモデル ID（所有者/モデル名）を入力してください。') from exc
    return repo


def list_gguf(value: str) -> dict[str, Any]:
    repo = resolve_repo(value)
    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except Exception as exc:
        raise ValueError('モデル情報を取得できません。接続とアクセス権を確認してください。') from exc
    files = [{'name': item.rfilename, 'size': item.size} for item in info.siblings or []
             if item.rfilename.lower().endswith('.gguf')]
    return {'repo': repo, 'files': sorted(files, key=lambda f: f['name'])}


class DownloadManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self._job: dict[str, Any] = {'status': 'idle'}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._job)

    def start(self, value: str, filename: str | None = None) -> dict[str, Any]:
        repo = resolve_repo(value)
        if filename is not None and (not isinstance(filename, str) or not filename.lower().endswith('.gguf')):
            raise ValueError('GGUF ファイル名が正しくありません。')
        with self._lock:
            if self._process is not None:
                raise RuntimeError('ダウンロードを実行中です。')
            command = ([sys.executable, '--download-worker'] if getattr(sys, 'frozen', False)
                       else [sys.executable, '-u', '-m', 'edama_studio.download_worker'])
            command.append(repo)
            if filename:
                command.append(filename)
            self._job = {'status': 'starting', 'repo': repo, 'filename': filename}
            try:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            except OSError:
                self._job = {'status': 'failed', 'repo': repo, 'error': 'ダウンロードを開始できませんでした。'}
                raise
            self._process = process
            threading.Thread(target=self._collect, args=(process,), daemon=True).start()
            return dict(self._job)

    def _collect(self, process: subprocess.Popen) -> None:
        assert process.stdout is not None
        for line in process.stdout:
            if not line.startswith('EDAMA_DOWNLOAD '):
                continue
            try:
                update = json.loads(line[len('EDAMA_DOWNLOAD '):])
            except ValueError:
                continue
            with self._lock:
                if self._job['status'] != 'cancelling':
                    self._job.update(update)
        process.stdout.close()
        code = process.wait()
        with self._lock:
            if self._job['status'] == 'cancelling':
                self._job['status'] = 'cancelled'
            elif self._job['status'] not in ('completed', 'failed'):
                self._job.update(status='failed', error=f'ダウンロードが途中で停止しました（終了コード {code}）。')
            self._process = None

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            process = self._process
            if process is not None and self._job['status'] not in ('completed', 'failed', 'cancelling'):
                self._job['status'] = 'cancelling'
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                threading.Thread(target=self._kill_if_stuck, args=(process,), daemon=True).start()
            return dict(self._job)

    @staticmethod
    def _kill_if_stuck(process: subprocess.Popen) -> None:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def shutdown(self) -> None:
        self.cancel()
        with self._lock:
            process = self._process
        if process is not None:
            self._kill_if_stuck(process)
