"""HTTP behaviour that clients rely on: revalidation, sampling fields, finish reasons and disconnects."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_kv_cache import _build_tiny_hybrid_model, _CacheTok

from edama_ft.schema import ChatTurn
from edama_studio.generation import SamplingParams
from edama_studio.runtime import RuntimeManager, RuntimeState
from edama_studio.server import _build_upstream_payload, create_studio_server


@pytest.fixture
def studio(tmp_path: Path) -> Iterator[tuple[int, RuntimeManager]]:
    tok = _CacheTok()
    manager = RuntimeManager(work_dir=tmp_path)
    manager.attach_preloaded_model(_build_tiny_hybrid_model(len(tok)), tok, model_id="tiny", model_format="bf16")
    server = create_studio_server(manager, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], manager
    server.shutdown()
    server.server_close()


def _request(port: int, method: str, path: str, body: dict | None = None, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(method, path, json.dumps(body) if body is not None else None, headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response, data


def _chat(port: int, **fields) -> dict:
    body = {"messages": [{"role": "user", "content": "雨の夜の話をして。"}], "temperature": 0, "max_tokens": 12, **fields}
    response, data = _request(port, "POST", "/v1/chat/completions", body)
    assert response.status == 200, data
    return json.loads(data)


def test_static_files_are_revalidated_instead_of_sent_again(studio) -> None:
    port, _ = studio
    response, data = _request(port, "GET", "/static/app.js")
    assert response.status == 200 and len(data) > 1000 and response.headers["Cache-Control"] == "no-cache"
    tag = {"If-None-Match": response.headers["ETag"]}
    response, data = _request(port, "GET", "/static/app.js", headers=tag)
    assert (response.status, data) == (304, b"")
    response, data = _request(port, "GET", "/static/styles.css", headers=tag)
    assert response.status == 200 and data


def test_openai_requests_honour_stop_null_fields_and_finish_reason(studio) -> None:
    port, _ = studio
    full = _chat(port, top_p=None, seed=None, stop=None)["choices"][0]
    assert full["finish_reason"] == "length"
    text = full["message"]["content"]
    stopped = _chat(port, stop=[text[4:6]])
    assert stopped["choices"][0]["finish_reason"] == "stop"
    assert stopped["choices"][0]["message"]["content"] == text[: text.index(text[4:6])]
    assert stopped["usage"]["completion_tokens"] == text.index(text[4:6]) + 2


def test_upstream_receives_only_the_fields_that_were_set() -> None:
    def payload(**fields) -> dict:
        sampling = SamplingParams(**fields)
        return _build_upstream_payload([ChatTurn("user", "a")], model_name="m", stream=False, sampling=sampling, enable_thinking=False)

    plain = payload()
    assert not {"min_p", "stop", "seed", "presence_penalty", "frequency_penalty", "dry_multiplier", "dry_base"} & plain.keys()
    full = payload(min_p=0.05, stop=("客:",), seed=0, dry_multiplier=0.6)
    assert (full["min_p"], full["stop"], full["seed"]) == (0.05, ["客:"], 0)
    assert (full["dry_multiplier"], full["dry_base"], full["dry_penalty_last_n"]) == (0.6, 1.75, 1024)


def test_changing_the_model_never_overlaps_with_a_reply(studio) -> None:
    port, manager = studio
    replies: list[dict] = []
    worker = threading.Thread(target=lambda: replies.append(_chat(port, max_tokens=100_000)))
    worker.start()
    while manager.state != RuntimeState.GENERATING:
        time.sleep(0.01)
    response, _ = _request(port, "POST", "/api/adapters", {})
    assert response.status == 429 and manager.state == RuntimeState.GENERATING
    response, _ = _request(port, "POST", "/api/unload", {})
    worker.join(timeout=5)
    assert response.status == 200 and manager.state == RuntimeState.UNLOADED
    assert replies[0]["usage"]["completion_tokens"] < 100_000


@pytest.mark.parametrize("stream", [False, True])
def test_a_closed_connection_frees_the_engine(studio, stream: bool) -> None:
    port, manager = studio
    body = json.dumps({"messages": [{"role": "user", "content": "雨。"}], "max_tokens": 100_000, "stream": stream}).encode()
    client = socket.create_connection(("127.0.0.1", port))
    client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    deadline = time.monotonic() + 10
    while manager.state != RuntimeState.GENERATING and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    assert manager.state == RuntimeState.GENERATING
    client.close()
    while manager.state == RuntimeState.GENERATING and time.monotonic() < deadline:
        time.sleep(0.01)
    assert manager.state == RuntimeState.READY
    assert _chat(port)["usage"]["completion_tokens"] == 12
