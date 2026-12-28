from __future__ import annotations

import http.client
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from edama_studio.model_cache import CacheConflict, ModelCache
from edama_studio.runtime import RuntimeManager
from edama_studio.server import create_studio_server

SHA = 'a' * 40


def cached(root: Path, repo: str, files: dict[str, bytes], revision: str = SHA):
    directory = root / ('models--' + repo.replace('/', '--'))
    blob_dir = directory / 'blobs'
    snapshot = directory / 'snapshots' / revision
    blob_dir.mkdir(parents=True, exist_ok=True)
    snapshot.mkdir(parents=True, exist_ok=True)
    (directory / 'refs').mkdir(exist_ok=True)
    (directory / 'refs' / 'main').write_text(revision)
    for index, (name, content) in enumerate(files.items()):
        blob = blob_dir / ('b' * 39 + str(index))
        blob.write_bytes(content)
        entry = snapshot / name
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.symlink_to(os.path.relpath(blob, entry.parent))
    return directory


def test_delete_only_selected_repo_even_with_duplicate_revision(tmp_path):
    a = cached(tmp_path, 'owner/one', {'model.gguf': b'1234', 'config.json': b'cfg'})
    b = cached(tmp_path, 'owner/two', {'model.gguf': b'5678'})
    manager = ModelCache(tmp_path)
    assert {m['repo_id'] for m in manager.list_models()['models']} == {'owner/one', 'owner/two'}
    plan = manager.plan({'repo_id': 'owner/one', 'kind': 'repo'})
    assert plan['reclaimable_bytes'] == 7
    result = manager.delete(plan['token'])
    assert result['repo_id'] == 'owner/one' and not a.exists()
    assert (b / 'snapshots' / SHA / 'model.gguf').read_bytes() == b'5678'
    with pytest.raises(CacheConflict, match='期限'):
        manager.delete(plan['token'])


def test_delete_gguf_without_deleting_shared_blob_or_sibling_file(tmp_path):
    root = cached(tmp_path, 'owner/one', {'first.gguf': b'first', 'second.gguf': b'second'})
    snapshot = root / 'snapshots' / SHA
    manager = ModelCache(tmp_path)
    if not manager.list_models()['file_deletion']:
        pytest.skip('file-level deletion needs a recent huggingface_hub')
    plan = manager.plan({'repo_id': 'owner/one', 'kind': 'file', 'revision': SHA, 'filename': 'first.gguf'})
    manager.delete(plan['token'])
    assert not (snapshot / 'first.gguf').exists()
    assert (snapshot / 'second.gguf').read_bytes() == b'second'


def test_file_deletion_preserves_blob_used_by_another_revision(tmp_path):
    root = cached(tmp_path, 'owner/one', {'model.gguf': b'weight'})
    second_sha = 'c' * 40
    second = root / 'snapshots' / second_sha
    second.mkdir()
    (second / 'model.gguf').symlink_to(os.path.relpath(root / 'blobs' / ('b' * 39 + '0'), second))
    manager = ModelCache(tmp_path)
    if not manager.list_models()['file_deletion']:
        pytest.skip('file-level deletion needs a recent huggingface_hub')
    plan = manager.plan({'repo_id': 'owner/one', 'kind': 'file', 'revision': SHA, 'filename': 'model.gguf'})
    assert plan['reclaimable_bytes'] == 0
    manager.delete(plan['token'])
    assert (second / 'model.gguf').read_bytes() == b'weight'


def test_refuse_external_blob_path(tmp_path):
    cache = tmp_path / 'cache'
    outside = tmp_path / 'important.gguf'
    outside.write_bytes(b'keep')
    directory = cached(cache, 'owner/one', {'model.gguf': b'old'})
    entry = directory / 'snapshots' / SHA / 'model.gguf'
    entry.unlink()
    entry.symlink_to(outside)
    manager = ModelCache(cache)
    if not manager.list_models()['file_deletion']:
        pytest.skip('file-level deletion needs a recent huggingface_hub')
    with pytest.raises(CacheConflict, match='キャッシュ外'):
        manager.plan({'repo_id': 'owner/one', 'kind': 'file', 'revision': SHA, 'filename': 'model.gguf'})
    assert outside.read_bytes() == b'keep'


def test_refuse_symlinked_repo_directory(tmp_path):
    outside = tmp_path / 'outside'
    target = cached(outside, 'owner/one', {'model.gguf': b'keep'})
    cache_root = tmp_path / 'cache'
    cache_root.mkdir()
    (cache_root / target.name).symlink_to(target, target_is_directory=True)
    manager = ModelCache(cache_root)
    assert not manager.list_models()['models']
    with pytest.raises(CacheConflict, match='安全'):
        manager.plan({'repo_id': 'owner/one', 'kind': 'repo'})
    assert (target / 'snapshots' / SHA / 'model.gguf').read_bytes() == b'keep'


def test_refuse_loaded_model_and_stale_confirmation(tmp_path):
    directory = cached(tmp_path, 'owner/one', {'model.gguf': b'keep'})
    manager = ModelCache(tmp_path)
    target = {'repo_id': 'owner/one', 'kind': 'repo'}
    plan = manager.plan(target)
    with pytest.raises(CacheConflict, match='読み込み中'):
        manager.delete(plan['token'], protected_dir=directory / 'snapshots' / SHA)
    plan = manager.plan(target)
    (directory / 'snapshots' / SHA / 'new.txt').write_text('added after review')
    with pytest.raises(CacheConflict, match='変更'):
        manager.delete(plan['token'])
    assert directory.exists()


def test_orphaned_partial_download_is_visible_and_can_be_deleted(tmp_path):
    blobs = tmp_path / 'models--owner--partial' / 'blobs'
    blobs.mkdir(parents=True)
    partial = blobs / 'abc.incomplete'
    partial.write_bytes(b'part')
    manager = ModelCache(tmp_path)
    entries = manager.list_models()['models']
    assert len(entries) == 1 and not entries[0]['can_delete_repo']
    assert entries[0]['partial_files'] == [{'filename': 'abc.incomplete', 'size_bytes': 4}]
    plan = manager.plan({'repo_id': 'owner/partial', 'kind': 'partial', 'filename': 'abc.incomplete'})
    partial.write_bytes(b'updated')
    with pytest.raises(CacheConflict, match='変更'):
        manager.delete(plan['token'])
    plan = manager.plan({'repo_id': 'owner/partial', 'kind': 'partial', 'filename': 'abc.incomplete'})
    assert manager.delete(plan['token'])['estimated_freed_bytes'] == 7
    assert not partial.exists() and blobs.exists()


def test_partial_cannot_point_outside_cache(tmp_path):
    blobs = tmp_path / 'cache' / 'models--owner--model' / 'blobs'
    blobs.mkdir(parents=True)
    outside = tmp_path / 'important'
    outside.write_bytes(b'keep')
    (blobs / 'unsafe.incomplete').symlink_to(outside)
    manager = ModelCache(tmp_path / 'cache')
    assert not manager.list_models()['models']
    with pytest.raises(CacheConflict):
        manager.plan({'repo_id': 'owner/model', 'kind': 'partial', 'filename': 'unsafe.incomplete'})
    assert outside.read_bytes() == b'keep'


def test_shared_xet_blob_remains_until_last_repo_deleted(tmp_path):
    shared = pytest.importorskip('huggingface_hub.utils._shared_blobs')
    a = cached(tmp_path, 'owner/one', {'model.gguf': b'shared'})
    b = cached(tmp_path, 'owner/two', {'model.gguf': b'shared'})
    blob_a, blob_b = a / 'blobs' / ('b' * 39 + '0'), b / 'blobs' / ('b' * 39 + '0')
    digest = '1' * 64
    assert shared.publish_blob_to_shared_store(blob_path=str(blob_a), xet_hash=digest, cache_dir=tmp_path, expected_size=6)
    blob_b.unlink()
    assert shared.try_link_from_shared_store(blob_path=str(blob_b), xet_hash=digest, cache_dir=tmp_path, expected_size=6)
    cache = ModelCache(tmp_path)
    first = cache.plan({'repo_id': 'owner/one', 'kind': 'repo'})
    assert first['reclaimable_bytes'] == 0
    cache.delete(first['token'])
    assert (b / 'snapshots' / SHA / 'model.gguf').read_bytes() == b'shared'
    second = cache.plan({'repo_id': 'owner/two', 'kind': 'repo'})
    assert second['reclaimable_bytes'] == 6
    cache.delete(second['token'])
    assert not shared.shared_blob_path(tmp_path, digest).exists()


def test_file_deletion_preserves_shared_xet_blob_in_other_repo(tmp_path):
    shared = pytest.importorskip('huggingface_hub.utils._shared_blobs')
    a = cached(tmp_path, 'owner/one', {'model.gguf': b'shared'})
    b = cached(tmp_path, 'owner/two', {'model.gguf': b'shared'})
    blob_a, blob_b = a / 'blobs' / ('b' * 39 + '0'), b / 'blobs' / ('b' * 39 + '0')
    digest = '2' * 64
    assert shared.publish_blob_to_shared_store(blob_path=str(blob_a), xet_hash=digest, cache_dir=tmp_path, expected_size=6)
    blob_b.unlink()
    assert shared.try_link_from_shared_store(blob_path=str(blob_b), xet_hash=digest, cache_dir=tmp_path, expected_size=6)
    cache = ModelCache(tmp_path)
    plan = cache.plan({'repo_id': 'owner/one', 'kind': 'file', 'revision': SHA, 'filename': 'model.gguf'})
    assert plan['reclaimable_bytes'] == 0
    cache.delete(plan['token'])
    assert (b / 'snapshots' / SHA / 'model.gguf').read_bytes() == b'shared'


def call(server, method, route, body=None, headers=None):
    conn = http.client.HTTPConnection('127.0.0.1', server.server_address[1], timeout=20)
    conn.request(method, route, json.dumps(body).encode() if body is not None else None,
                 headers or {'Content-Type': 'application/json'})
    response = conn.getresponse()
    data = json.loads(response.read())
    conn.close()
    return response.status, data


def test_api_requires_same_origin_and_blocks_active_work(tmp_path):
    root = tmp_path / 'cache'
    repo = cached(root, 'owner/one', {'model.gguf': b'abc'})
    manager = RuntimeManager(tmp_path / 'work')
    manager.model_cache = ModelCache(root)
    server = create_studio_server(manager, host='127.0.0.1', port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        target = {'repo_id': 'owner/one', 'kind': 'repo'}
        assert call(server, 'GET', '/api/model-cache', headers={'Origin': 'https://example.com'})[0] == 403
        assert call(server, 'GET', '/api/model-cache', headers={'Host': 'example.com'})[0] == 403
        assert call(server, 'POST', '/api/model-cache/plan', target, {'Content-Type': 'application/json', 'Origin': 'https://example.com'})[0] == 403
        assert call(server, 'POST', '/api/model-cache/plan', target, {'Content-Type': 'text/plain'})[0] == 415
        code, plan = call(server, 'POST', '/api/model-cache/plan', target)
        assert code == 200
        manager.jobs['job'] = SimpleNamespace(status='running')
        assert call(server, 'POST', '/api/model-cache/delete', {'token': plan['token']})[0] == 409
        assert repo.exists()
        manager.jobs.clear()
        manager.downloads._process = object()
        assert call(server, 'POST', '/api/model-cache/delete', {'token': plan['token']})[0] == 409
        manager.downloads._process = None
        assert call(server, 'POST', '/api/model-cache/delete', {'token': plan['token']})[0] == 200
        assert not repo.exists()
    finally:
        manager.downloads._process = None
        server.shutdown()
        server.server_close()
