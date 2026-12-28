"""Inspect and delete model entries from the Hugging Face Hub cache."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from huggingface_hub import scan_cache_dir
from huggingface_hub.constants import HF_HUB_CACHE
from huggingface_hub.utils import validate_repo_id


class CacheConflict(RuntimeError):
    pass


class ModelCache:
    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self.root = Path(cache_dir or HF_HUB_CACHE).expanduser().resolve()
        self._lock = threading.RLock()
        self._plans: dict[str, tuple[float, dict[str, Any], str]] = {}

    def _scan(self):
        if not self.root.exists():
            return None
        return scan_cache_dir(self.root)

    def _partial_files(self) -> dict[str, list[Path]]:
        """Find resumable incomplete files even when a repo has no snapshot yet."""
        result: dict[str, list[Path]] = {}
        if not self.root.is_dir():
            return result
        for repo_dir in self.root.glob('models--*'):
            if repo_dir.is_symlink() or not repo_dir.is_dir():
                continue
            repo_id = repo_dir.name[len('models--'):].replace('--', '/')
            try:
                validate_repo_id(repo_id)
            except Exception:
                continue
            blobs = repo_dir / 'blobs'
            if blobs.is_symlink() or not blobs.is_dir():
                continue
            for file in blobs.glob('*.incomplete'):
                if file.is_file() and not file.is_symlink():
                    result.setdefault(repo_id, []).append(file)
        return result

    def _partial(self, selection: dict[str, Any]) -> tuple[Path, Path]:
        filename = selection.get('filename')
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise CacheConflict('未完了ファイルの指定が正しくありません。')
        files = self._partial_files().get(selection['repo_id'], [])
        found = [f for f in files if f.name == filename]
        if len(found) != 1:
            raise CacheConflict('未完了ファイルが見つかりません。一覧を更新してください。')
        return found[0].parent.parent, found[0]

    @staticmethod
    def _partial_fingerprint(path: Path) -> str:
        stat = path.lstat()
        return f'{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}'

    def _repo(self, info, repo_id: str):
        matches = [r for r in info.repos if r.repo_type == 'model' and r.repo_id == repo_id]
        if len(matches) != 1:
            raise CacheConflict('対象のモデルがキャッシュに見つかりません。一覧を更新してください。')
        repo = matches[0]
        # Reject cache roots or parent directories redirected outside the selected cache.
        if repo.repo_path.is_symlink() or repo.repo_path.parent.resolve() != self.root:
            raise CacheConflict('安全に確認できないキャッシュパスです。')
        return repo

    def _strategy(self, info, selection: dict[str, Any]):
        repo = self._repo(info, selection['repo_id'])
        if selection['kind'] == 'repo':
            # Revision hashes may be identical across repos. Restrict the scan view to this repo.
            subset = dataclasses.replace(info, repos=frozenset((repo,)))
            strategy = subset.delete_revisions(*(r.commit_hash for r in repo.revisions))
            if strategy.repos != frozenset((repo.repo_path,)):
                raise CacheConflict('キャッシュの削除対象を確認できません。')
            return repo, strategy
        if selection['kind'] != 'file' or not hasattr(info, 'delete_files'):
            raise CacheConflict('この環境ではファイル単位の削除に対応していません。')
        revisions = [r for r in repo.revisions if r.commit_hash == selection.get('revision')]
        if len(revisions) != 1:
            raise CacheConflict('対象のモデルバージョンが見つかりません。')
        revision = revisions[0]
        files = [f for f in revision.files if f.file_path.relative_to(revision.snapshot_path).as_posix() == selection.get('filename')
                 and f.file_name.lower().endswith('.gguf')]
        if len(files) != 1:
            raise CacheConflict('対象の GGUF ファイルが見つかりません。')
        strategy = info.delete_files(*files)
        # The library can follow a snapshot symlink to an arbitrary blob path. Only remove entries
        # inside this repo; regular repo blobs may themselves be symlinks to the Hub shared store.
        for path in (*strategy.files, *strategy.blobs, *strategy.refs, *strategy.snapshots, *strategy.repos):
            if not path.is_relative_to(repo.repo_path) or not path.parent.resolve().is_relative_to(repo.repo_path.resolve()):
                raise CacheConflict('キャッシュ外を参照するファイルは削除できません。')
        return repo, strategy

    @staticmethod
    def _fingerprint(repo, strategy) -> str:
        entries = []
        for revision in sorted(repo.revisions, key=lambda x: x.commit_hash):
            for file in sorted(revision.files, key=lambda x: str(x.file_path)):
                st = file.file_path.lstat()
                entries.append((revision.commit_hash, str(file.file_path), str(file.blob_path),
                                st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns))
            entries.append((revision.commit_hash, sorted(revision.refs)))
        # A whole-repo deletion also removes partial downloads and local files that aren't
        # indexed as snapshot entries. Reconfirm if any of them changed after the preview.
        if strategy.repos:
            for current, dirs, files in os.walk(repo.repo_path, followlinks=False):
                dirs.sort()
                for name in sorted((*dirs, *files)):
                    path = Path(current) / name
                    st = path.lstat()
                    entries.append((str(path), st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns))
        data = {'files': entries, 'free': strategy.expected_freed_size,
                'remove': sorted(str(p) for p in (*getattr(strategy, 'files', ()), *strategy.blobs,
                                                  *strategy.refs, *strategy.snapshots, *strategy.repos))}
        return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def list_models(self) -> dict[str, Any]:
        with self._lock:
            info = self._scan()
            if info is None:
                return {'cache_dir': str(self.root), 'models': [], 'warnings': 0, 'file_deletion': False}
            result = []
            skipped = 0
            for repo in sorted((r for r in info.repos if r.repo_type == 'model'), key=lambda r: r.repo_id.casefold()):
                try:
                    repo, strategy = self._strategy(info, {'repo_id': repo.repo_id, 'kind': 'repo'})
                    gguf = []
                    if hasattr(info, 'delete_files'):
                        for revision in sorted(repo.revisions, key=lambda r: r.commit_hash):
                            for f in sorted(revision.files, key=lambda f: str(f.file_path)):
                                if f.file_name.lower().endswith('.gguf'):
                                    gguf.append({'filename': f.file_path.relative_to(revision.snapshot_path).as_posix(),
                                                 'revision': revision.commit_hash, 'size_bytes': f.size_on_disk})
                    result.append({'repo_id': repo.repo_id, 'size_bytes': repo.size_on_disk,
                                   'reclaimable_bytes': strategy.expected_freed_size,
                                   'revisions': len(repo.revisions), 'files': repo.nb_files, 'gguf_files': gguf,
                                   'can_delete_repo': True, 'partial_files': []})
                except (CacheConflict, OSError, ValueError):
                    skipped += 1
                    continue
            by_id = {item['repo_id']: item for item in result}
            for repo_id, files in self._partial_files().items():
                if repo_id not in by_id:
                    entry = {'repo_id': repo_id, 'size_bytes': 0, 'reclaimable_bytes': 0,
                             'revisions': 0, 'files': 0, 'gguf_files': [], 'can_delete_repo': False,
                             'partial_files': []}
                    result.append(entry)
                    by_id[repo_id] = entry
                for file in sorted(files):
                    try:
                        by_id[repo_id]['partial_files'].append({'filename': file.name, 'size_bytes': file.stat().st_size})
                    except OSError:
                        pass
            result.sort(key=lambda item: item['repo_id'].casefold())
            return {'cache_dir': str(self.root), 'models': result, 'warnings': len(info.warnings) + skipped,
                    'file_deletion': hasattr(info, 'delete_files')}

    def plan(self, selection: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(selection.get('repo_id'), str) or selection.get('kind') not in ('repo', 'file', 'partial'):
            raise ValueError('削除対象が正しくありません。')
        with self._lock:
            info = self._scan()
            if info is None:
                raise CacheConflict('キャッシュが見つかりません。一覧を更新してください。')
            if selection['kind'] == 'partial':
                _, file = self._partial(selection)
                repo_id = selection['repo_id']
                fingerprint = self._partial_fingerprint(file)
                reclaimable = file.stat().st_size
            else:
                repo, strategy = self._strategy(info, selection)
                repo_id = repo.repo_id
                fingerprint = self._fingerprint(repo, strategy)
                reclaimable = strategy.expected_freed_size
            now = time.monotonic()
            self._plans = {k: v for k, v in self._plans.items() if v[0] > now}
            token = secrets.token_urlsafe(24)
            self._plans[token] = (now + 300, dict(selection), fingerprint)
            return {'token': token, 'repo_id': repo_id, 'kind': selection['kind'],
                    'filename': selection.get('filename'), 'revision': selection.get('revision'),
                    'reclaimable_bytes': reclaimable, 'cache_dir': str(self.root)}

    def delete(self, token: str, *, protected_dir: Path | None = None, protected_model_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            item = self._plans.pop(token, None)
            if item is None or item[0] <= time.monotonic():
                raise CacheConflict('確認の有効期限が切れました。一覧からやり直してください。')
            _, selection, fingerprint = item
            info = self._scan()
            if info is None:
                raise CacheConflict('キャッシュが見つかりません。一覧を更新してください。')
            if selection['kind'] == 'partial':
                repo_path, file = self._partial(selection)
                repo_id = selection['repo_id']
                current_fingerprint = self._partial_fingerprint(file)
            else:
                repo, strategy = self._strategy(info, selection)
                repo_path, repo_id = repo.repo_path, repo.repo_id
                current_fingerprint = self._fingerprint(repo, strategy)
            if protected_model_id == repo_id or (protected_dir is not None and protected_dir.resolve().is_relative_to(repo_path.resolve())):
                raise CacheConflict('読み込み中のモデルは削除できません。アンロードしてからお試しください。')
            if current_fingerprint != fingerprint:
                raise CacheConflict('確認後にキャッシュが変更されました。一覧からやり直してください。')
            if selection['kind'] == 'partial':
                size = file.stat().st_size
                try:
                    file.unlink()
                except OSError as exc:
                    raise CacheConflict('未完了ファイルを削除できませんでした。') from exc
                return {'repo_id': repo_id, 'kind': 'partial', 'estimated_freed_bytes': size}
            try:
                strategy.execute()
            except OSError as exc:
                raise CacheConflict('削除を完了できませんでした。アクセス権とキャッシュの状態を確認してください。') from exc
            remaining = [p for p in (*getattr(strategy, 'files', ()), *strategy.repos,
                                     *strategy.snapshots, *strategy.refs, *strategy.blobs)
                         if p.exists() or p.is_symlink()]
            if remaining:
                raise CacheConflict('一部のファイルを削除できませんでした。一覧を更新してください。')
            return {'repo_id': repo.repo_id, 'kind': selection['kind'],
                    'estimated_freed_bytes': strategy.expected_freed_size}
