"""Isolated, cancellable Hugging Face download process."""
from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
from tqdm.auto import tqdm

_output_lock = threading.Lock()
_last_update = 0.0
_single_file = False


def emit(**data: object) -> None:
    with _output_lock:
        print('EDAMA_DOWNLOAD ' + json.dumps(data, ensure_ascii=False), flush=True)


class Progress(tqdm):
    """Report completed files; individual transfer bars vary across Hub versions."""
    def __init__(self, *args, **kwargs):
        self._file_bar = str(kwargs.get('desc', '')).startswith('Fetching')
        self._byte_bar = _single_file and kwargs.get('unit') == 'B' and 'transfer' not in str(kwargs.get('desc', '')).lower()
        self._byte_total = kwargs.get('total')
        self._done = kwargs.get('initial', 0) or 0
        kwargs['disable'] = True
        super().__init__(*args, **kwargs)

    def update(self, n=1):
        global _last_update
        self._done += n
        if (self._file_bar or self._byte_bar) and time.monotonic() - _last_update > 0.2:
            _last_update = time.monotonic()
            if self._byte_bar:
                emit(bytes_done=self._done, bytes_total=self._byte_total)
            else:
                emit(files_done=self._done)
        return super().update(n)


def run(repo: str, filename: str | None) -> None:
    global _single_file
    info = HfApi().model_info(repo, files_metadata=True)
    names = [s.rfilename for s in info.siblings or []]
    gguf = [name for name in names if name.lower().endswith('.gguf')]
    if filename:
        if filename not in gguf:
            raise ValueError('選択した GGUF ファイルがリポジトリにありません。')
        plan = [hf_hub_download(repo, filename, revision=info.sha, dry_run=True)]
    else:
        if gguf:
            raise ValueError('GGUF ファイルを選択してください。')
        plan = snapshot_download(repo, revision=info.sha, dry_run=True)
    sizes_known = all(item.file_size is not None for item in plan)
    total = sum(item.file_size or 0 for item in plan) if sizes_known else None
    remaining = sum(item.file_size or 0 for item in plan if item.will_download) if sizes_known else None
    cache = Path(HF_HUB_CACHE).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free
    if remaining is not None and remaining > free:
        raise ValueError(f'空き容量が不足しています。必要: {remaining / 2**30:.2f} GiB、空き: {free / 2**30:.2f} GiB')
    emit(status='downloading', total_bytes=total, remaining_bytes=remaining,
         total_files=len(plan), files_done=0, free_bytes=free)
    if filename:
        _single_file = True
        path = hf_hub_download(repo, filename, revision=info.sha, tqdm_class=Progress)
    else:
        # Download the default revision so subsequent model loads can resolve its cache ref.
        path = snapshot_download(repo, tqdm_class=Progress)
    emit(status='completed', path=str(path), files_done=len(plan))


def main() -> int:
    try:
        run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    except ValueError as exc:
        emit(status='failed', error=str(exc))
        return 1
    except Exception as exc:
        emit(status='failed', error=f'ダウンロードに失敗しました（{type(exc).__name__}）。接続、リポジトリへのアクセス権、空き容量を確認してください。')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
