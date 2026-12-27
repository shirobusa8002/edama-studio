"""Discover and load locally installed models through LM Studio's supported APIs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class LMStudioError(RuntimeError):
    pass


def _lms_executable() -> str:
    binary = shutil.which('lms')
    if binary:
        return binary
    name = 'lms.exe' if sys.platform == 'win32' else 'lms'
    candidates = [Path.home() / '.lmstudio' / 'bin' / name]
    if sys.platform == 'win32' and os.environ.get('USERPROFILE'):
        candidates.append(Path(os.environ['USERPROFILE']) / '.lmstudio' / 'bin' / name)
    for path in candidates:
        if path.is_file():
            return str(path)
    raise LMStudioError('LM Studio の CLI（lms）が見つかりません。LM Studio をインストールして一度起動してください。')


def _run_lms(*args: str, timeout: int = 30) -> str:
    try:
        result = subprocess.run([_lms_executable(), *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LMStudioError('LM Studio に接続できません。LM Studio が起動しているか確認してください。') from exc
    if result.returncode:
        raise LMStudioError('LM Studio の操作に失敗しました。LM Studio の状態とモデルを確認してください。')
    return result.stdout


def _json_lms(*args: str) -> Any:
    try:
        return json.loads(_run_lms(*args, '--json'))
    except (ValueError, TypeError) as exc:
        raise LMStudioError('LM Studio の応答を読み取れませんでした。LM Studio を更新してください。') from exc


def list_models() -> list[dict[str, Any]]:
    raw = _json_lms('ls')
    if not isinstance(raw, list):
        raise LMStudioError('LM Studio のモデル一覧を読み取れませんでした。')
    result = []
    for item in raw:
        if not isinstance(item, dict) or item.get('type') != 'llm':
            continue
        key, path = item.get('modelKey'), item.get('path')
        if not isinstance(key, str) or not key or not isinstance(path, str):
            continue
        result.append({'key': key, 'path': path, 'name': item.get('displayName') or key,
                       'format': item.get('format'), 'size_bytes': item.get('sizeBytes'),
                       'quantization': (item.get('quantization') or {}).get('name')})
    return result


def resolve_model(model_ref: str, explicit: str | None = None) -> dict[str, Any]:
    models = list_models()
    if explicit:
        matches = [m for m in models if m['path'] == explicit or m['key'] == explicit]
    else:
        # Model paths in LM Studio are <publisher>/<repo>/<file>, not HF cache paths.
        target = model_ref.strip().strip('/').casefold()
        def matches_ref(item: dict[str, Any]) -> bool:
            path = item['path'].replace('\\', '/').casefold()
            return path == target or path.startswith(target + '/') or target.endswith('/' + path)
        matches = [m for m in models if matches_ref(m)]
    if not matches:
        raise LMStudioError('選択したモデルが LM Studio に見つかりません。LM Studio でダウンロードするか、保存済みモデルの一覧から選択してください。')
    if len(matches) != 1:
        raise LMStudioError('複数のモデルが見つかりました。LM Studio の保存済みモデル一覧から一つ選択してください。')
    selected = matches[0]
    return {**selected, 'ambiguous_key': sum(m['key'] == selected['key'] for m in models) > 1}


def server_url() -> str:
    status = _json_lms('server', 'status')
    if not isinstance(status, dict):
        raise LMStudioError('LM Studio サーバーの状態を読み取れませんでした。')
    if not status.get('running'):
        _run_lms('server', 'start', '--bind', '127.0.0.1', timeout=60)
        status = _json_lms('server', 'status')
    port = status.get('port') if isinstance(status, dict) else None
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise LMStudioError('LM Studio サーバーを起動できませんでした。')
    return f'http://127.0.0.1:{port}'


def headers() -> dict[str, str]:
    result = {'Content-Type': 'application/json'}
    if token := os.environ.get('LM_API_TOKEN'):
        result['Authorization'] = f'Bearer {token}'
    return result


def _request(base: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers=headers(), method='POST' if body is not None else 'GET')
    try:
        with urllib.request.urlopen(request, timeout=600 if body is not None else 15) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise LMStudioError('LM Studio の認証に失敗しました。LM_API_TOKEN を設定して Edama Studio を再起動してください。') from exc
        raise LMStudioError(f'LM Studio がモデルの読み込みを拒否しました（HTTP {exc.code}）。LM Studio のログと空きメモリを確認してください。') from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise LMStudioError('LM Studio サーバーに接続できません。Developer 画面とサーバー設定を確認してください。') from exc
    if not isinstance(result, dict):
        raise LMStudioError('LM Studio の応答を読み取れませんでした。')
    return result


def api_selection(listing: dict[str, Any], model: dict[str, Any]) -> tuple[str, str | None]:
    models = listing.get('models')
    if not isinstance(models, list):
        raise LMStudioError('LM Studio API のモデル一覧を読み取れませんでした。')
    available = next((item for item in models if isinstance(item, dict) and item.get('key') == model['key'] and item.get('type') == 'llm'), None)
    if available is None:
        raise LMStudioError('選択したモデルが LM Studio サーバーに見つかりません。')
    selected_key = model['key']
    variants = available.get('variants') or []
    if variants and model.get('quantization'):
        quant = ''.join(c for c in str(model['quantization']).lower() if c.isalnum())
        matches = [v for v in variants if isinstance(v, str) and '@' in v and
                   ''.join(c for c in v.rsplit('@', 1)[1].lower() if c.isalnum()) == quant]
        if len(matches) != 1:
            raise LMStudioError('選択した量子化形式を LM Studio の API で特定できません。')
        selected_key = matches[0]
    elif model.get('ambiguous_key'):
        raise LMStudioError('同じモデル ID の複数の形式を LM Studio の API で区別できません。')
    loaded = available.get('loaded_instances') or []
    if (not variants or available.get('selected_variant') == selected_key) and loaded:
        if isinstance(loaded[0], dict) and isinstance(loaded[0].get('id'), str):
            return selected_key, loaded[0]['id']
    return selected_key, None


def load_model(base: str, model: dict[str, Any], listing: dict[str, Any] | None = None) -> str:
    listing = listing if listing is not None else _request(base, '/api/v1/models')
    selected_key, instance = api_selection(listing, model)
    if instance:
        return instance
    response = _request(base, '/api/v1/models/load', {'model': selected_key})
    instance = response.get('instance_id') or response.get('model_instance_id')
    if response.get('status') != 'loaded' or not isinstance(instance, str) or not instance:
        raise LMStudioError('LM Studio からモデル読み込みの完了を確認できませんでした。')
    return instance
