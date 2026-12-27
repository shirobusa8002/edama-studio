from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from edama_studio import lmstudio
from edama_studio.runtime import RuntimeManager
from edama_studio.server import create_studio_server

REPO = 'StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-novel-ja-abliterated-gguf'
MODEL = {'key': 'edama-novel', 'path': REPO + '/novel-Q4.gguf', 'name': 'Novel',
         'format': 'gguf', 'quantization': 'Q4', 'size_bytes': 1024}


def test_resolve_requires_exact_local_match(monkeypatch):
    monkeypatch.setattr(lmstudio, 'list_models', lambda: [MODEL])
    assert lmstudio.resolve_model(REPO.lower())['key'] == 'edama-novel'
    assert lmstudio.resolve_model('ignored', MODEL['path'])['key'] == 'edama-novel'
    with pytest.raises(lmstudio.LMStudioError, match='見つかりません'):
        lmstudio.resolve_model(REPO + '-different')
    monkeypatch.setattr(lmstudio, 'list_models', lambda: [MODEL, {**MODEL, 'path': REPO + '/other.gguf'}])
    with pytest.raises(lmstudio.LMStudioError, match='複数'):
        lmstudio.resolve_model(REPO)


def test_variant_matching_and_reuse():
    variants = {'models': [{'key': 'edama-novel', 'type': 'llm',
                            'variants': ['edama-novel@q4', 'edama-novel@q8'],
                            'selected_variant': 'edama-novel@q4',
                            'loaded_instances': [{'id': 'existing'}]}]}
    assert lmstudio.api_selection(variants, MODEL) == ('edama-novel@q4', 'existing')
    assert lmstudio.api_selection(variants, {**MODEL, 'quantization': 'Q8'}) == ('edama-novel@q8', None)
    with pytest.raises(lmstudio.LMStudioError):
        lmstudio.api_selection(variants, {**MODEL, 'quantization': 'Q2'})


def test_server_start_uses_loopback_and_existing_port(monkeypatch):
    states = iter([{'running': False}, {'running': True, 'port': 1337}])
    commands = []
    monkeypatch.setattr(lmstudio, '_json_lms', lambda *args: next(states))
    monkeypatch.setattr(lmstudio, '_run_lms', lambda *args, **kwargs: commands.append(args))
    assert lmstudio.server_url() == 'http://127.0.0.1:1337'
    assert commands == [('server', 'start', '--bind', '127.0.0.1')]


def test_running_server_is_not_restarted(monkeypatch):
    monkeypatch.setattr(lmstudio, '_json_lms', lambda *args: {'running': True, 'port': 1234})
    monkeypatch.setattr(lmstudio, '_run_lms', lambda *args, **kwargs: pytest.fail('server must not be restarted'))
    assert lmstudio.server_url() == 'http://127.0.0.1:1234'


class FakeLM(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    models = []
    requests = []
    loads = 0

    def log_message(self, *args):
        pass

    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        assert self.path == '/api/v1/models'
        self.send_json({'models': self.models})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.requests.append((self.path, body, self.headers.get('Authorization')))
        if self.path == '/api/v1/models/load':
            type(self).loads += 1
            self.models[0]['loaded_instances'] = [{'id': 'instance-123'}]
            self.send_json({'status': 'loaded', 'instance_id': 'instance-123'})
        elif body.get('stream'):
            data = ('data: ' + json.dumps({'choices': [{'delta': {'content': 'hello'}, 'finish_reason': None}]}) + '\n\n'
                    'data: ' + json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}]}) + '\n\n'
                    'data: [DONE]\n\n').encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_json({'model': 'instance-123', 'choices': [{'message': {'role': 'assistant', 'content': 'hello'}, 'finish_reason': 'stop'}],
                            'usage': {'prompt_tokens': 3, 'completion_tokens': 1, 'total_tokens': 4}})


def request(server, path, body=None):
    conn = http.client.HTTPConnection('127.0.0.1', server.server_address[1], timeout=20)
    conn.request('POST' if body is not None else 'GET', path,
                 json.dumps(body).encode() if body is not None else None,
                 {'Content-Type': 'application/json'})
    res = conn.getresponse()
    data = res.read()
    conn.close()
    return res.status, data


def test_load_button_and_all_chat_routes_use_selected_instance(tmp_path, monkeypatch):
    FakeLM.models = [{'key': MODEL['key'], 'type': 'llm', 'loaded_instances': []}]
    FakeLM.requests, FakeLM.loads = [], 0
    upstream = ThreadingHTTPServer(('127.0.0.1', 0), FakeLM)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    monkeypatch.setattr(lmstudio, 'list_models', lambda: [MODEL])
    monkeypatch.setattr(lmstudio, 'server_url', lambda: f'http://127.0.0.1:{upstream.server_address[1]}')
    monkeypatch.setenv('LM_API_TOKEN', 'test-token')
    manager = RuntimeManager(tmp_path)
    studio = create_studio_server(manager, port=0)
    threading.Thread(target=studio.serve_forever, daemon=True).start()
    try:
        status, data = request(studio, '/api/lmstudio/models')
        assert status == 200 and json.loads(data)['models'][0]['path'] == MODEL['path']
        status, data = request(studio, '/api/load', {'model_id': REPO})
        result = json.loads(data)
        assert status == 200 and result['state'] == 'ready'
        assert result['upstream_provider'] == 'lmstudio' and result['upstream_model_id'] == 'instance-123'
        assert FakeLM.loads == 1
        body = {'model': 'edama-studio', 'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 2}
        for path, payload in [('/v1/chat/completions', body),
                              ('/v1/chat/completions', {**body, 'stream': True}),
                              ('/api/rp/chat', body), ('/api/novel/write', {'prompt': 'hello', 'max_tokens': 2})]:
            code, data = request(studio, path, payload)
            assert code == 200 and b'hello' in data, (path, data)
            remote = FakeLM.requests[-1]
            assert remote[0] == '/v1/chat/completions'
            assert remote[1]['model'] == 'instance-123' and remote[2] == 'Bearer test-token'
            assert 'cache_prompt' not in remote[1] and 'id_slot' not in remote[1]
        status, _ = request(studio, '/api/load', {'model_id': REPO})
        assert status == 200 and FakeLM.loads == 1
        status, data = request(studio, '/api/unload', {})
        assert status == 200 and json.loads(data)['upstream_openai_url'] is None
        assert FakeLM.models[0]['loaded_instances'] == [{'id': 'instance-123'}]
    finally:
        studio.shutdown(); studio.server_close(); upstream.shutdown(); upstream.server_close()


def test_missing_model_does_not_unload_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(lmstudio, 'list_models', lambda: [])
    manager = RuntimeManager(tmp_path)
    manager.model_id = 'existing'
    with pytest.raises(lmstudio.LMStudioError, match='見つかりません'):
        manager.load_model(REPO)
    assert manager.model_id == 'existing'
