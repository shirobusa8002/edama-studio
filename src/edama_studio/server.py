from __future__ import annotations

import json
import ipaddress
import mimetypes
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlsplit

from edama_ft.schema import ChatTurn
from edama_studio.compaction import (
    HeuristicTokenEstimator,
    compact_novel_turns,
    compact_rp_turns,
    normalize_incoming_messages,
)
from edama_studio.generation import SamplingParams, ThinkContentSplitter, collect_chat_completion, stream_chat_events
from edama_studio.presets import list_presets_payload
from edama_studio.lmstudio import LMStudioError
from edama_studio.model_cache import CacheConflict
from edama_studio.runtime import DEFAULT_HEADROOM_GIB, RuntimeManager, RuntimeState

_PKG_DIR = Path(__file__).resolve().parent
_STATIC_DIR = _PKG_DIR / "static"
_ASSETS_DIR = _PKG_DIR / "assets"
_REPO_ROOT = _PKG_DIR.parents[1]
def _resolve_doc(name: str) -> Path:
    packaged = _PKG_DIR / "docs" / name
    return packaged if packaged.is_file() else (_REPO_ROOT / name)


_DOCS_ALLOWLIST = {
    "AI_AGENT_HOWTO_JA.md": _resolve_doc("AI_AGENT_HOWTO_JA.md"),
    "CHARACTER_GUIDE_JA.md": _resolve_doc("CHARACTER_GUIDE_JA.md"),
}


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _sse_line(payload: dict[str, Any] | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n".encode("utf-8")


_FALLBACK_TOKEN_ESTIMATOR = HeuristicTokenEstimator()
_CLIENT_GONE_ERRORS = (BrokenPipeError, ConnectionAbortedError, ConnectionResetError)


def _build_upstream_payload(
    turns: list[ChatTurn],
    *,
    model_name: str,
    stream: bool,
    sampling: SamplingParams,
    enable_thinking: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [t.to_dict() for t in turns],
        "stream": bool(stream),
        "max_tokens": max(1, sampling.max_new_tokens),
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "top_k": sampling.top_k,
        "repeat_penalty": sampling.repetition_penalty,
        "repetition_penalty": sampling.repetition_penalty,
        "cache_prompt": True,
        "id_slot": 0,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    # Fields the request left alone are not sent, so the defaults of the upstream server stay in effect.
    optional = ["min_p", "presence_penalty", "frequency_penalty"]
    if sampling.dry_multiplier:
        optional += ["dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n"]
    payload.update({name: getattr(sampling, name) for name in optional if getattr(sampling, name)})
    if sampling.stop:
        payload["stop"] = list(sampling.stop)
    if sampling.seed is not None:
        payload["seed"] = sampling.seed
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return payload


def create_studio_server(
    manager: RuntimeManager,
    host: str = "127.0.0.1",
    port: int = 7860,
    *,
    desktop: bool = False,
) -> ThreadingHTTPServer:
    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _desktop_origin_allowed(self, origin: str) -> bool:
            try:
                parts = urlsplit(origin)
                return (parts.scheme in ("http", "https") and parts.hostname in ("127.0.0.1", "localhost", "::1")
                        and parts.username is None and parts.password is None
                        and not parts.path and not parts.query and not parts.fragment
                        and (parts.port is None or 1 <= parts.port <= 65535))
            except ValueError:
                return False

        def _send_cors(self) -> None:
            if not desktop:
                self.send_header("Access-Control-Allow-Origin", "*")
            elif self.headers.get("Origin") and self._desktop_origin_allowed(self.headers["Origin"]):
                self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _desktop_request_allowed(self) -> bool:
            if not desktop:
                return True
            port = self.server.server_address[1]
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host in (f"127.0.0.1:{port}", f"localhost:{port}") and (origin is None or self._desktop_origin_allowed(origin)):
                return True
            self.close_connection = True
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid local origin"})
            return False

        def _cache_request_allowed(self) -> bool:
            """Cache deletion is local and same-origin even when the general API allows CORS."""
            port = self.server.server_address[1]
            host = self.headers.get("Host", "").lower()
            origin = self.headers.get("Origin")
            try:
                local_client = ipaddress.ip_address(self.client_address[0]).is_loopback
                valid_host = host in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}")
                parsed = urlsplit(origin) if origin else None
                valid_origin = parsed is None or (parsed.scheme == "http" and parsed.netloc.lower() == host
                                                  and not parsed.path and not parsed.query and not parsed.fragment)
            except ValueError:
                local_client = valid_host = valid_origin = False
            if local_client and valid_host and valid_origin:
                return True
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "キャッシュ管理はこの端末からのみ利用できます。"})
            return False

        def _send_json(self, status: int, obj: Any) -> None:
            body = _json_bytes(obj)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str | None = None) -> None:
            if not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path.name}"})
                return
            stat = path.stat()
            etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
            if self.headers.get("If-None-Match") == etag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self._send_cors()
                self.end_headers()
                return
            data = path.read_bytes()
            ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype == "application/javascript":
                ctype = f"{ctype}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _client_gone(self) -> bool:
            """True once the client has closed the connection, which a reply without output would not notice otherwise."""
            timeout = self.connection.gettimeout()
            try:
                self.connection.setblocking(False)
                return self.connection.recv(1, socket.MSG_PEEK) == b""
            except BlockingIOError:
                return False
            except OSError:
                return True
            finally:
                self.connection.settimeout(timeout)

        def _begin_sse(self) -> None:
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._send_cors()
            self.end_headers()

        def do_OPTIONS(self) -> None:
            if not self._desktop_request_allowed():
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if not self._desktop_request_allowed():
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_file(_STATIC_DIR / "index.html", "text/html")
                return
            if path.startswith("/static/"):
                name = Path(path[len("/static/") :]).name
                self._send_file(_STATIC_DIR / name)
                return
            if path.startswith("/assets/"):
                name = Path(path[len("/assets/") :]).name
                self._send_file(_ASSETS_DIR / name)
                return
            if path.startswith("/api/docs/"):
                name = Path(path[len("/api/docs/") :]).name
                doc = _DOCS_ALLOWLIST.get(name)
                if doc is None or not doc.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Document not found: {name}"})
                    return
                self._send_file(doc, "text/markdown")
                return
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, manager.get_status())
                return
            if path == "/api/presets":
                self._send_json(HTTPStatus.OK, list_presets_payload())
                return
            if path == "/api/downloads":
                self._send_json(HTTPStatus.OK, manager.downloads.status())
                return
            if path == "/api/model-cache":
                if not self._cache_request_allowed():
                    return
                try:
                    result = manager.model_cache.list_models()
                except (OSError, ValueError) as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"キャッシュを読み取れません: {exc}"})
                    return
                self._send_json(HTTPStatus.OK, result)
                return
            if path == "/api/lmstudio/models":
                from edama_studio import lmstudio
                try:
                    models = lmstudio.list_models()
                except lmstudio.LMStudioError as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, {"models": models})
                return
            if path == "/api/characters":
                self._send_json(HTTPStatus.OK, {"characters": manager.list_characters()})
                return
            if path == "/api/jobs":
                self._send_json(HTTPStatus.OK, {"jobs": [j.to_dict() for j in manager.jobs.values()]})
                return
            if path == "/v1/models":
                now_ts = int(time.time())
                models = []
                if manager.model_id:
                    models.append(
                        {
                            "id": manager.model_id,
                            "object": "model",
                            "created": now_ts,
                            "owned_by": "studio-yebisu",
                        }
                    )
                if manager.upstream_openai_url:
                    models.append(
                        {
                            "id": "llama-server-upstream",
                            "object": "model",
                            "created": now_ts,
                            "owned_by": "llama-server",
                        }
                    )
                models.append(
                    {
                        "id": "edama-studio",
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "studio-yebisu",
                    }
                )
                self._send_json(HTTPStatus.OK, {"object": "list", "data": models})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            if not self._desktop_request_allowed():
                return
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if path in ("/api/model-cache/plan", "/api/model-cache/delete"):
                    if not self._cache_request_allowed():
                        return
                    if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                        self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "JSON 形式で指定してください。"})
                        return
                    try:
                        if path.endswith("/plan"):
                            result = manager.model_cache.plan(body)
                        else:
                            if not manager._gen_lock.acquire(blocking=False):
                                raise CacheConflict("モデルの読み込み・生成中は削除できません。")
                            try:
                                with manager.downloads._lock, manager.model_cache._lock:
                                    if manager.downloads._process is not None:
                                        raise CacheConflict("ダウンロード中は削除できません。完了または中止してからお試しください。")
                                    if any(job.status == "running" for job in manager.jobs.values()):
                                        raise CacheConflict("学習中は削除できません。学習の完了後にお試しください。")
                                    result = manager.model_cache.delete(str(body.get("token", "")),
                                        protected_dir=manager.resolved_model_dir, protected_model_id=manager.model_id)
                            finally:
                                manager._gen_lock.release()
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    except CacheConflict as exc:
                        self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, result)
                    return
                if path == "/api/downloads/files":
                    from edama_studio.downloads import list_gguf
                    try:
                        result = list_gguf(str(body.get("model_id", "")))
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, result)
                    return
                if path == "/api/downloads/start":
                    try:
                        result = manager.downloads.start(str(body.get("model_id", "")), body.get("filename"))
                    except ValueError as exc:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                        return
                    except RuntimeError as exc:
                        self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                        return
                    self._send_json(HTTPStatus.OK, result)
                    return
                if path == "/api/downloads/cancel":
                    self._send_json(HTTPStatus.OK, manager.downloads.cancel())
                    return
                if path == "/api/abort":
                    manager.abort_event.set()
                    self._send_json(HTTPStatus.OK, {"aborted": True})
                    return
                if path in ("/api/unload", "/api/load", "/api/adapters"):
                    if path == "/api/load" and str(body.get("model_id", "")).strip().lower().endswith(".gguf"):
                        if not self._cache_request_allowed():
                            return
                    # These change the model itself. Loading and unloading end a running reply, adapters wait for the user.
                    ends_reply = path != "/api/adapters"
                    if ends_reply:
                        manager.abort_event.set()
                    if not manager._gen_lock.acquire(timeout=60.0 if ends_reply else 0.0):
                        self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成または編集を実行中です。"})
                        return
                    try:
                        if path == "/api/unload":
                            res = manager.unload_model()
                        elif path == "/api/load":
                            res = manager.load_model(
                                str(body.get("model_id", "")),
                                vram_budget_gib=body.get("vram_budget_gib"),
                                headroom_gib=float(body.get("headroom_gib") or DEFAULT_HEADROOM_GIB),
                                lora_path=body.get("lora_path") or None,
                                engram_path=body.get("engram_path") or None,
                                engram_cpu_offload=bool(body.get("engram_cpu_offload", True)),
                                cpu_moe_threads=body.get("cpu_moe_threads"),
                                cpu_only=bool(body.get("cpu_only", False)),
                                use_ane=bool(body.get("use_ane", False)),
                                lm_studio_model=body.get("lm_studio_model") or None,
                                apple_mode=body.get("apple_mode", "standard"),
                                apple_cpu_layers=body.get("apple_cpu_layers", 4),
                            )
                        else:
                            res = manager.switch_adapters(
                                lora_path=body.get("lora_path"),
                                engram_path=body.get("engram_path"),
                                engram_cpu_offload=body.get("engram_cpu_offload"),
                            )
                    finally:
                        manager._gen_lock.release()
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/compaction":
                    res = manager.update_compaction_config(
                        enabled=body.get("enabled"),
                        mode=body.get("mode"),
                        rp_max_input_tokens=body.get("rp_max_input_tokens"),
                        novel_max_input_tokens=body.get("novel_max_input_tokens"),
                        target_ratio=body.get("target_ratio"),
                        summary_budget_tokens=body.get("summary_budget_tokens"),
                    )
                    self._send_json(HTTPStatus.OK, {"compaction": res})
                    return
                if path == "/api/kv-cache":
                    action = str(body.get("action", "")).strip().lower()
                    if action == "clear" or bool(body.get("clear", False)):
                        res = manager.clear_kv_cache()
                    else:
                        res = manager.update_kv_cache_config(
                            enabled=body.get("enabled"),
                            max_slots=body.get("max_slots"),
                            cpu_offload_snapshots=body.get("cpu_offload_snapshots"),
                            compress_kv_int8=body.get("compress_kv_int8"),
                            prefill_chunk_tokens=body.get("prefill_chunk_tokens"),
                        )
                    self._send_json(HTTPStatus.OK, {"kv_cache": res, "status": manager.get_status()})
                    return
                if path == "/api/upstream":
                    raw_url = body.get("upstream_openai_url")
                    if raw_url is None and "url" in body:
                        raw_url = body.get("url")
                    url = manager.set_upstream_openai_url(str(raw_url) if raw_url is not None else None)
                    self._send_json(HTTPStatus.OK, {"upstream_openai_url": url, "status": manager.get_status()})
                    return
                if path == "/api/rp/compact":
                    if not self._require_ready_model():
                        return
                    if not manager._gen_lock.acquire(blocking=False):
                        self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成または圧縮を実行中です。"})
                        return
                    try:
                        res = manager.compact_rp_history_llm(
                            list(body.get("messages", [])),
                            keep_recent_turns=int(body.get("keep_recent_turns", 6)),
                        )
                    finally:
                        manager._gen_lock.release()
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/characters/save":
                    res = manager.save_character(
                        str(body.get("slug", "character")),
                        dict(body.get("profile", {})),
                        body.get("lore"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/characters/import":
                    res = manager.import_character_files(
                        str(body.get("slug", "character")),
                        list(body.get("files", [])),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/characters/train-lora":
                    with manager.model_cache._lock:
                        job = manager.start_lora_training_job(
                            str(body.get("slug", "character")),
                            lora_loops=int(body.get("lora_loops", 3)),
                            max_steps=int(body.get("max_steps", 120)),
                        )
                    self._send_json(HTTPStatus.OK, job)
                    return
                if path == "/api/rp/engram-edit":
                    if not manager._gen_lock.acquire(blocking=False):
                        self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成または編集を実行中です。"})
                        return
                    try:
                        res = manager.run_live_engram_edit(
                            dict(body.get("lore_data", {})),
                            base_engram_dir=body.get("base_engram_dir") or None,
                            output_name=str(body.get("output_name", "custom_engram")),
                            steps=body.get("steps"),
                            lr=body.get("lr"),
                            lambda_anchor=body.get("lambda_anchor"),
                        )
                    finally:
                        manager._gen_lock.release()
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/novel/plan":
                    self._handle_novel_plan(body)
                    return
                if path == "/api/novel/write":
                    self._handle_novel_write(body)
                    return
                if path == "/api/rp/chat":
                    self._handle_rp_chat(body)
                    return
                if path == "/v1/chat/completions":
                    self._handle_openai_chat(body)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            except LMStudioError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def _require_ready_model(self, allow_upstream: bool = False) -> bool:
            if allow_upstream and manager.upstream_openai_url:
                return True
            if manager.model is None or manager.tokenizer is None:
                self._send_json(
                    HTTPStatus.CONFLICT,
                    {"error": "モデルが未ロードです。「エンジン設定」タブからモデルを読み込むか外部 llama-server URL を設定してください。"},
                )
                return False
            return True

        def _active_tokenizer(self) -> Any:
            return manager.tokenizer if manager.tokenizer is not None else _FALLBACK_TOKEN_ESTIMATOR

        def _parse_turns(self, raw_msgs: list[dict[str, Any]]) -> list[ChatTurn]:
            turns, _, _ = normalize_incoming_messages(raw_msgs)
            return turns

        def _proxy_upstream_studio_sse(
            self,
            upstream_base: str,
            turns: list[ChatTurn],
            *,
            sampling: SamplingParams,
            enable_thinking: bool,
            stop_on_think_end: bool,
            compaction_stats: dict[str, Any] | None = None,
        ) -> None:
            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成を実行中です。"})
                return
            lock_held = True

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    manager.state = RuntimeState.READY if manager.model is not None or manager.upstream_provider in ("lmstudio", "gguf") else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING
            self._begin_sse()
            t0 = time.perf_counter()
            t_first: float | None = None
            think_parts: list[str] = []
            content_parts: list[str] = []
            splitter = ThinkContentSplitter(start_in_think=False)
            delta_chunks = 0
            upstream_usage: dict[str, Any] | None = None
            try:
                payload = _build_upstream_payload(
                    turns,
                    model_name=manager.upstream_model_id or manager.model_id or "edama-studio",
                    stream=True,
                    sampling=sampling,
                    enable_thinking=enable_thinking,
                )
                if manager.upstream_provider == "lmstudio":
                    from edama_studio.lmstudio import headers as lm_headers
                    payload = {k: v for k, v in payload.items() if k in {"model", "messages", "stream", "max_tokens", "temperature", "top_p", "top_k", "repeat_penalty", "presence_penalty", "frequency_penalty", "stop", "seed", "stream_options"}}
                    headers = {**lm_headers(), "Accept": "text/event-stream"}
                else:
                    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
                if manager.gguf_server is not None and upstream_base == manager.gguf_server.url:
                    headers["Authorization"] = "Bearer " + manager.gguf_server.key
                req = urllib.request.Request(
                    f"{upstream_base}/v1/chat/completions",
                    data=_json_bytes(payload),
                    headers=headers,
                    method="POST",
                )
                stop_early = False
                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw_line in resp:
                        if manager.abort_event.is_set() or stop_early:
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            if data_str == "[DONE]":
                                break
                            continue
                        chunk_obj = json.loads(data_str)
                        if isinstance(chunk_obj.get("usage"), dict):
                            upstream_usage = dict(chunk_obj["usage"])
                        choices = chunk_obj.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or choices[0].get("message") or {}
                        r_piece = delta.get("reasoning_content") or ""
                        if r_piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            delta_chunks += 1
                            think_parts.append(r_piece)
                            self.wfile.write(_sse_line({"type": "think_delta", "text": r_piece}))
                            self.wfile.flush()
                        c_piece = delta.get("content") or ""
                        if c_piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            delta_chunks += 1
                            for ev_type, piece in splitter.feed(c_piece):
                                if ev_type == "think_delta":
                                    think_parts.append(piece)
                                else:
                                    if stop_on_think_end:
                                        stop_early = True
                                        break
                                    content_parts.append(piece)
                                self.wfile.write(_sse_line({"type": ev_type, "text": piece}))
                                self.wfile.flush()
                if not stop_early:
                    for ev_type, piece in splitter.flush():
                        if ev_type == "think_delta":
                            think_parts.append(piece)
                        elif not stop_on_think_end:
                            content_parts.append(piece)
                        if not (stop_on_think_end and ev_type == "content_delta"):
                            self.wfile.write(_sse_line({"type": ev_type, "text": piece}))
                            self.wfile.flush()

                t_end = time.perf_counter()
                elapsed = max(1e-6, t_end - t0)
                ttft_s = (t_first - t0) if t_first is not None else elapsed
                comp_tok = int((upstream_usage or {}).get("completion_tokens") or delta_chunks)
                prompt_tok = int(
                    (upstream_usage or {}).get("prompt_tokens")
                    or (compaction_stats or {}).get("compacted_prompt_tokens", 0)
                )
                raw_prompt_tok = int((compaction_stats or {}).get("raw_prompt_tokens", prompt_tok))
                if t_first is not None and comp_tok > 1 and (t_end - t_first) > 5e-3:
                    decode_tps = round(max(1, comp_tok - 1) / max(1e-3, t_end - t_first), 2)
                else:
                    decode_tps = round(comp_tok / elapsed, 2)
                stats = {
                    "prompt_tokens": prompt_tok,
                    "raw_prompt_tokens": raw_prompt_tok,
                    "compacted": bool((compaction_stats or {}).get("compacted", False)),
                    "evicted_turns": int((compaction_stats or {}).get("evicted_turns", 0)),
                    "kept_turns": int((compaction_stats or {}).get("kept_turns", max(0, len(turns) - 1))),
                    "summary_tokens": int((compaction_stats or {}).get("summary_tokens", 0)),
                    "compaction": compaction_stats,
                    "kv_cache": manager.prefix_cache.get_stats(),
                    "upstream_openai_url": upstream_base,
                    "completion_tokens": comp_tok,
                    "elapsed_s": round(elapsed, 3),
                    "ttft_s": round(ttft_s, 3),
                    "decode_tok_per_s": decode_tps,
                    "tok_per_s": round(comp_tok / elapsed, 2),
                    "peak_alloc_gib": 0.0,
                    "peak_reserved_gib": 0.0,
                    "aborted": bool(manager.abort_event.is_set()),
                }
                manager.last_gen_stats = stats
                _release_gen_lock()
                self.wfile.write(
                    _sse_line(
                        {
                            "type": "done",
                            "reasoning_content": "".join(think_parts).strip(),
                            "content": "".join(content_parts).strip(),
                            "stats": stats,
                        }
                    )
                )
                self.wfile.flush()
            except _CLIENT_GONE_ERRORS:
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                try:
                    self.wfile.write(_sse_line({"type": "error", "error": str(exc)}))
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                _release_gen_lock()

        def _proxy_upstream_openai(
            self,
            upstream_base: str,
            turns: list[ChatTurn],
            *,
            model_name: str,
            stream: bool,
            sampling: SamplingParams,
            enable_thinking: bool,
            comp_dict: dict[str, Any],
        ) -> None:
            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": {"message": "Generation busy."}})
                return
            lock_held = True

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    manager.state = RuntimeState.READY if manager.model is not None or manager.upstream_provider in ("lmstudio", "gguf") else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            t0 = time.perf_counter()
            try:
                payload = _build_upstream_payload(
                    turns,
                    model_name=manager.upstream_model_id or model_name,
                    stream=stream,
                    sampling=sampling,
                    enable_thinking=enable_thinking,
                )
                if manager.upstream_provider == "lmstudio":
                    from edama_studio.lmstudio import headers as lm_headers
                    payload = {k: v for k, v in payload.items() if k in {"model", "messages", "stream", "max_tokens", "temperature", "top_p", "top_k", "repeat_penalty", "presence_penalty", "frequency_penalty", "stop", "seed", "stream_options"}}
                    headers = {**lm_headers(), "Accept": "text/event-stream" if stream else "application/json"}
                else:
                    headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"}
                if manager.gguf_server is not None and upstream_base == manager.gguf_server.url:
                    headers["Authorization"] = "Bearer " + manager.gguf_server.key
                req = urllib.request.Request(
                    f"{upstream_base}/v1/chat/completions",
                    data=_json_bytes(payload),
                    headers=headers,
                    method="POST",
                )
                if not stream:
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        resp_obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                    usage = resp_obj.get("usage")
                    if not isinstance(usage, dict):
                        usage = {}
                        resp_obj["usage"] = usage
                    p_tok = int(usage.get("prompt_tokens") or comp_dict["compacted_prompt_tokens"])
                    c_tok = int(usage.get("completion_tokens") or 0)
                    usage["prompt_tokens"] = p_tok
                    usage["completion_tokens"] = c_tok
                    usage["total_tokens"] = int(usage.get("total_tokens") or (p_tok + c_tok))
                    usage["compaction"] = comp_dict
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    manager.last_gen_stats = {
                        "prompt_tokens": p_tok,
                        "raw_prompt_tokens": int(comp_dict["raw_prompt_tokens"]),
                        "compacted": bool(comp_dict["compacted"]),
                        "evicted_turns": int(comp_dict["evicted_turns"]),
                        "kept_turns": int(comp_dict["kept_turns"]),
                        "summary_tokens": int(comp_dict["summary_tokens"]),
                        "compaction": comp_dict,
                        "upstream_openai_url": upstream_base,
                        "completion_tokens": c_tok,
                        "elapsed_s": round(elapsed, 3),
                        "tok_per_s": round(c_tok / elapsed, 2),
                    }
                    _release_gen_lock()
                    self._send_json(HTTPStatus.OK, resp_obj)
                    return

                self._begin_sse()
                saw_usage = False
                saw_done = False
                delta_count = 0
                last_id = cid
                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw_line in resp:
                        if manager.abort_event.is_set():
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            elapsed = max(1e-6, time.perf_counter() - t0)
                            manager.last_gen_stats = {
                                "prompt_tokens": int(comp_dict["compacted_prompt_tokens"]),
                                "raw_prompt_tokens": int(comp_dict["raw_prompt_tokens"]),
                                "compacted": bool(comp_dict["compacted"]),
                                "evicted_turns": int(comp_dict["evicted_turns"]),
                                "kept_turns": int(comp_dict["kept_turns"]),
                                "summary_tokens": int(comp_dict["summary_tokens"]),
                                "compaction": comp_dict,
                                "upstream_openai_url": upstream_base,
                                "completion_tokens": delta_count,
                                "elapsed_s": round(elapsed, 3),
                                "tok_per_s": round(delta_count / elapsed, 2),
                            }
                            _release_gen_lock()
                            if not saw_usage:
                                p_tok = int(comp_dict["compacted_prompt_tokens"])
                                usage_chunk = {
                                    "id": last_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": p_tok,
                                        "completion_tokens": delta_count,
                                        "total_tokens": p_tok + delta_count,
                                        "compaction": comp_dict,
                                    },
                                }
                                self.wfile.write(_sse_line(usage_chunk))
                            self.wfile.write(_sse_line("[DONE]"))
                            self.wfile.flush()
                            saw_done = True
                            break
                        chunk_obj = json.loads(data_str)
                        if chunk_obj.get("id"):
                            last_id = str(chunk_obj["id"])
                        choices = chunk_obj.get("choices") or []
                        if choices:
                            d_obj = choices[0].get("delta") or {}
                            if d_obj.get("content") or d_obj.get("reasoning_content"):
                                delta_count += 1
                        if isinstance(chunk_obj.get("usage"), dict):
                            chunk_obj["usage"]["compaction"] = comp_dict
                            saw_usage = True
                        self.wfile.write(_sse_line(chunk_obj))
                        self.wfile.flush()
                if not saw_done:
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    manager.last_gen_stats = {
                        "prompt_tokens": int(comp_dict["compacted_prompt_tokens"]),
                        "raw_prompt_tokens": int(comp_dict["raw_prompt_tokens"]),
                        "compacted": bool(comp_dict["compacted"]),
                        "evicted_turns": int(comp_dict["evicted_turns"]),
                        "kept_turns": int(comp_dict["kept_turns"]),
                        "summary_tokens": int(comp_dict["summary_tokens"]),
                        "compaction": comp_dict,
                        "upstream_openai_url": upstream_base,
                        "completion_tokens": delta_count,
                        "elapsed_s": round(elapsed, 3),
                        "tok_per_s": round(delta_count / elapsed, 2),
                    }
                    _release_gen_lock()
                    if not saw_usage:
                        p_tok = int(comp_dict["compacted_prompt_tokens"])
                        self.wfile.write(
                            _sse_line(
                                {
                                    "id": last_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": p_tok,
                                        "completion_tokens": delta_count,
                                        "total_tokens": p_tok + delta_count,
                                        "compaction": comp_dict,
                                    },
                                }
                            )
                        )
                    self.wfile.write(_sse_line("[DONE]"))
                    self.wfile.flush()
            except _CLIENT_GONE_ERRORS:
                manager.abort_event.set()
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                if not stream:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": {"message": str(exc)}})
                else:
                    try:
                        self.wfile.write(_sse_line({"error": {"message": str(exc)}}))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
                    except Exception:
                        pass
            finally:
                _release_gen_lock()

        def _stream_events_sse(
            self,
            turns: list[ChatTurn],
            *,
            sampling: SamplingParams,
            enable_thinking: bool,
            prefill_think: str | None = None,
            stop_on_think_end: bool = False,
            compaction_stats: dict[str, Any] | None = None,
        ) -> None:
            if manager.upstream_openai_url:
                self._proxy_upstream_studio_sse(
                    manager.upstream_openai_url,
                    turns,
                    sampling=sampling,
                    enable_thinking=enable_thinking,
                    stop_on_think_end=stop_on_think_end,
                    compaction_stats=compaction_stats,
                )
                return
            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": "別の生成を実行中です。"})
                return
            lock_held = True

            def _save_stats(st: dict[str, Any]) -> None:
                manager.last_gen_stats = st

            events = stream_chat_events(
                manager.model,
                manager.tokenizer,
                turns,
                sampling=sampling,
                enable_thinking=enable_thinking,
                prefill_think=prefill_think,
                stop_on_think_end=stop_on_think_end,
                sidecar=manager.sidecar,
                prefix_cache=manager.prefix_cache,
                abort_event=manager.abort_event,
                is_cancelled=self._client_gone,
                on_done_stats=_save_stats,
                compaction_stats=compaction_stats,
            )

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    events.close()  # returns once the generation thread has stopped
                    manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING
            self._begin_sse()
            try:
                for ev in events:
                    if ev.get("type") in ("done", "error"):
                        _release_gen_lock()
                    self.wfile.write(_sse_line(ev))
                    self.wfile.flush()
            except _CLIENT_GONE_ERRORS:
                pass
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                try:
                    self.wfile.write(_sse_line({"type": "error", "error": str(exc)}))
                    self.wfile.flush()
                except Exception:
                    pass
            finally:
                _release_gen_lock()

        def _handle_novel_plan(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            system_p = str(body.get("system", "あなたは情景描写と人物心理に優れた日本の小説家です。"))
            user_p = str(body.get("prompt", ""))
            turns = [ChatTurn(role="system", content=system_p), ChatTurn(role="user", content=user_p)]
            self._stream_events_sse(
                turns,
                sampling=SamplingParams.from_request(body, max_new_tokens=360, repetition_penalty=1.05),
                enable_thinking=True,
                stop_on_think_end=True,
            )

        def _handle_novel_write(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            system_p = str(body.get("system", "あなたは情景描写と人物心理に優れた日本の小説家です。"))
            prompt_p = str(body.get("prompt", ""))
            chapters = [str(c) for c in body.get("previous_chapters", [])]
            cfg = manager.compaction_config
            max_in = int(body.get("max_input_tokens") or cfg.novel_max_input_tokens)
            mode = str(body.get("compaction_mode") or cfg.effective_mode())
            if mode not in ("extractive", "sliding", "off"):
                mode = cfg.effective_mode()
            comp_res = compact_novel_turns(
                system_p,
                chapters,
                prompt_p,
                self._active_tokenizer(),
                max_input_tokens=max_in,
                mode=mode,  # type: ignore[arg-type]
                digest_cache=manager.digest_cache,
            )
            plot = body.get("plot")
            use_think = bool(body.get("enable_thinking", False)) and not plot
            self._stream_events_sse(
                comp_res.turns,
                sampling=SamplingParams.from_request(body, max_new_tokens=640, temperature=0.72, repetition_penalty=1.08),
                enable_thinking=use_think,
                prefill_think=str(plot) if plot else None,
                compaction_stats=comp_res.stats.to_dict(),
            )

        def _handle_rp_chat(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            cfg = manager.compaction_config
            max_in = int(body.get("max_input_tokens") or cfg.rp_max_input_tokens)
            mode = str(body.get("compaction_mode") or cfg.effective_mode())
            if mode not in ("extractive", "sliding", "off"):
                mode = cfg.effective_mode()
            comp_res = compact_rp_turns(
                list(body.get("messages", [])),
                self._active_tokenizer(),
                max_input_tokens=max_in,
                target_ratio=cfg.target_ratio,
                mode=mode,  # type: ignore[arg-type]
                system_budget_ratio=cfg.system_budget_ratio,
                summary_budget_tokens=cfg.summary_budget_tokens,
                min_recent_messages=cfg.min_recent_messages,
                digest_cache=manager.digest_cache,
                epoch_store=manager.epoch_store,
            )
            self._stream_events_sse(
                comp_res.turns,
                sampling=SamplingParams.from_request(body, max_new_tokens=280, repetition_penalty=1.06),
                enable_thinking=bool(body.get("enable_thinking", False)),
                compaction_stats=comp_res.stats.to_dict(),
            )

        def _handle_openai_chat(self, body: dict[str, Any]) -> None:
            if not self._require_ready_model(allow_upstream=True):
                return
            extra = body.get("extra_body") or {}
            cfg = manager.compaction_config
            max_in = int(body.get("max_input_tokens") or extra.get("max_input_tokens") or cfg.rp_max_input_tokens)
            mode = str(body.get("compaction_mode") or extra.get("compaction_mode") or cfg.effective_mode())
            if mode not in ("extractive", "sliding", "off"):
                mode = cfg.effective_mode()
            comp_res = compact_rp_turns(
                list(body.get("messages", [])),
                self._active_tokenizer(),
                max_input_tokens=max_in,
                target_ratio=cfg.target_ratio,
                mode=mode,  # type: ignore[arg-type]
                system_budget_ratio=cfg.system_budget_ratio,
                summary_budget_tokens=cfg.summary_budget_tokens,
                min_recent_messages=cfg.min_recent_messages,
                digest_cache=manager.digest_cache,
                epoch_store=manager.epoch_store,
            )
            turns = comp_res.turns
            comp_dict = comp_res.stats.to_dict()
            kwargs_t = body.get("chat_template_kwargs") or extra.get("chat_template_kwargs") or {}
            enable_thinking = bool(
                body.get("enable_thinking", extra.get("enable_thinking", kwargs_t.get("enable_thinking", False)))
            )
            sampling = SamplingParams.from_request(body, max_new_tokens=320)
            stream = bool(body.get("stream", False))
            model_name = str(body.get("model") or manager.model_id or "edama-studio")

            if manager.upstream_openai_url:
                self._proxy_upstream_openai(
                    manager.upstream_openai_url,
                    turns,
                    model_name=model_name,
                    stream=stream,
                    sampling=sampling,
                    enable_thinking=enable_thinking,
                    comp_dict=comp_dict,
                )
                return

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not manager._gen_lock.acquire(blocking=False):
                self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": {"message": "Generation busy."}})
                return
            lock_held = True

            def _save_stats(st: dict[str, Any]) -> None:
                manager.last_gen_stats = st

            events = stream_chat_events(
                manager.model,
                manager.tokenizer,
                turns,
                sampling=sampling,
                enable_thinking=enable_thinking,
                sidecar=manager.sidecar,
                prefix_cache=manager.prefix_cache,
                abort_event=manager.abort_event,
                is_cancelled=self._client_gone,
                on_done_stats=_save_stats,
                compaction_stats=comp_dict,
            )

            def _release_gen_lock() -> None:
                nonlocal lock_held
                if lock_held:
                    events.close()  # returns once the generation thread has stopped
                    manager.state = RuntimeState.READY if manager.model is not None else RuntimeState.UNLOADED
                    lock_held = False
                    manager._gen_lock.release()

            manager.abort_event.clear()
            manager.state = RuntimeState.GENERATING

            try:
                if not stream:
                    done = collect_chat_completion(events)
                    st = done["stats"]
                    msg: dict[str, Any] = {"role": "assistant", "content": done["content"]}
                    if done["reasoning_content"]:
                        msg["reasoning_content"] = done["reasoning_content"]
                    _release_gen_lock()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "message": msg, "finish_reason": st.get("finish_reason", "stop")}],
                            "usage": {
                                "prompt_tokens": int(st.get("prompt_tokens", 0)),
                                "completion_tokens": int(st.get("completion_tokens", 0)),
                                "total_tokens": int(st.get("prompt_tokens", 0)) + int(st.get("completion_tokens", 0)),
                                "compaction": comp_dict,
                                "kv_cache": st.get("kv_cache"),
                            },
                        },
                    )
                    return

                self._begin_sse()
                first_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                self.wfile.write(_sse_line(first_chunk))
                self.wfile.flush()
                for ev in events:
                    if ev["type"] == "think_delta":
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"reasoning_content": ev["text"]}, "finish_reason": None}],
                        }
                        self.wfile.write(_sse_line(chunk))
                        self.wfile.flush()
                    elif ev["type"] == "content_delta":
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                        }
                        self.wfile.write(_sse_line(chunk))
                        self.wfile.flush()
                    elif ev["type"] == "done":
                        st = ev.get("stats") or {}
                        p_tok = int(st.get("prompt_tokens", 0))
                        c_tok = int(st.get("completion_tokens", 0))
                        end_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": st.get("finish_reason", "stop")}],
                            "usage": {
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": p_tok + c_tok,
                                "compaction": comp_dict,
                                "kv_cache": st.get("kv_cache"),
                            },
                        }
                        _release_gen_lock()
                        self.wfile.write(_sse_line(end_chunk))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
                    elif ev["type"] == "error":
                        manager.last_error = str(ev["error"])
                        _release_gen_lock()
                        self.wfile.write(_sse_line({"error": {"message": ev["error"]}}))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
            except _CLIENT_GONE_ERRORS:
                pass
            except Exception as exc:
                manager.last_error = str(exc)
                _release_gen_lock()
                if not stream:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                else:
                    try:
                        self.wfile.write(_sse_line({"error": {"message": str(exc)}}))
                        self.wfile.write(_sse_line("[DONE]"))
                        self.wfile.flush()
                    except Exception:
                        pass
            finally:
                _release_gen_lock()

    return ThreadingHTTPServer((host, int(port)), StudioHandler)
