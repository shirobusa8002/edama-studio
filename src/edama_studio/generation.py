from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from typing import Any

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from edama_ft.collator import render_prompt_for_inference
from edama_ft.engram import EdamaEngramSidecar
from edama_ft.schema import ChatTurn
from edama_studio.compaction import compact_rp_turns
from edama_studio.fast_decode import fast_generate, is_fast_decode_enabled
from edama_studio.kv_cache import HybridPrefixCache, cache_kwarg_name

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_SPECIAL_STOP_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|padding|>")
_DRY_BREAKER_CHARS = "\n:\"*「」『』"
_IDLE_TIMEOUT_S = 600.0
# Keep one persistent worker thread so OpenMP retains its warm thread team across requests.
_GEN_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="edama-gen")


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    repetition_penalty: float = 1.0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = 1024
    stop: tuple[str, ...] = ()
    seed: int | None = None

    @classmethod
    def from_request(cls, body: Mapping[str, Any], **defaults: Any) -> SamplingParams:
        """Read the sampling fields of a request body or its `extra_body`. Missing and null fields take the defaults."""
        extra = body.get("extra_body") or {}

        def _get(*names: str) -> Any:
            return next((src[n] for src in (body, extra) for n in names if src.get(n) is not None), None)

        casts: dict[Any, Callable[[Any], Any]] = {"int": int, "float": float}
        values = dict(defaults)
        for f in fields(cls):
            raw = _get(f.name)
            if raw is not None and f.type in casts:
                values[f.name] = casts[f.type](raw)
        limit = _get("max_tokens", "max_completion_tokens")
        if limit is not None and int(limit) > 0:  # some clients send 0 or -1 for "not set"
            values["max_new_tokens"] = int(limit)
        stop = _get("stop")
        if stop is not None:
            values["stop"] = tuple(s for s in ([stop] if isinstance(stop, str) else stop) if s)
        seed = _get("seed")
        if seed is not None and int(seed) >= 0:  # llama.cpp clients send -1 for a random seed
            values["seed"] = int(seed)
        return cls(**values)


class _PresenceFrequencyPenalty(LogitsProcessor):
    """OpenAI style penalties, counted over the reply only."""

    def __init__(self, presence: float, frequency: float, prompt_len: int) -> None:
        self.presence = presence
        self.frequency = frequency
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        reply = input_ids[:, self.prompt_len :]
        counts = torch.zeros_like(scores).scatter_add_(1, reply, torch.ones_like(reply, dtype=scores.dtype))
        return scores - self.presence * (counts > 0) - self.frequency * counts


@lru_cache(maxsize=1)
def _dry_breaker_ids(tokenizer) -> frozenset[int]:
    """Tokens that touch dialogue structure. Quotes and line breaks repeat in every reply and must stay free to do so."""
    texts = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
    return frozenset(i for i, text in enumerate(texts) if any(c in text for c in _DRY_BREAKER_CHARS))


class _DryPenalty(LogitsProcessor):
    """DRY: a token that would extend a sequence already present in the recent context loses score exponentially."""

    _MAX_MATCH = 50  # keeps base ** match finite

    def __init__(self, sampling: SamplingParams, breakers: frozenset[int]) -> None:
        self.multiplier = sampling.dry_multiplier
        self.base = sampling.dry_base
        self.allowed_length = max(1, sampling.dry_allowed_length)
        self.last_n = max(0, sampling.dry_penalty_last_n)  # 0 reads the whole context
        self.breakers = breakers

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        ids = input_ids[0, -self.last_n :].tolist()
        suffix = 0
        for token in reversed(ids[-self._MAX_MATCH :]):
            if token in self.breakers:
                break
            suffix += 1
        longest: dict[int, int] = {}
        for end in range(len(ids) - 1):
            match = 0
            while match < min(suffix, end + 1) and ids[end - match] == ids[-1 - match]:
                match += 1
            follower = ids[end + 1]
            if match >= self.allowed_length and match > longest.get(follower, 0) and follower not in self.breakers:
                longest[follower] = match
        if not longest:
            return scores
        tokens = torch.tensor(list(longest), device=scores.device)
        penalty = torch.tensor(
            [[self.multiplier * self.base ** (match - self.allowed_length) for match in longest.values()]],
            dtype=scores.dtype,
            device=scores.device,
        )
        return scores.index_add(1, tokens, penalty, alpha=-1)


def _penalty_processors(sampling: SamplingParams, tokenizer, prompt_len: int) -> LogitsProcessorList:
    processors = LogitsProcessorList()
    if sampling.presence_penalty or sampling.frequency_penalty:
        processors.append(_PresenceFrequencyPenalty(sampling.presence_penalty, sampling.frequency_penalty, prompt_len))
    if sampling.dry_multiplier > 0.0 and sampling.dry_penalty_last_n:
        processors.append(_DryPenalty(sampling, _dry_breaker_ids(tokenizer)))
    return processors


class _HaltEvent(threading.Event):
    """Stop flag of one request. It also follows the shared abort button."""

    def __init__(self, shared: threading.Event | None) -> None:
        super().__init__()
        self._shared = shared

    def is_set(self) -> bool:
        return super().is_set() or (self._shared is not None and self._shared.is_set())


class ThinkContentSplitter:
    """Incrementally separate <think>...</think> reasoning from final content across token boundaries.

    A stop string ends the reply only in the final content, so the model can still mention it while reasoning.
    """

    def __init__(self, start_in_think: bool, stop_strings: tuple[str, ...] = ()) -> None:
        self.in_think = start_in_think
        self.stop_strings = stop_strings
        self.stopped = False
        self.buf = ""
        self._lstrip_after_close = False

    def _safe_prefix_len(self, text: str, markers: tuple[str, ...]) -> int:
        hold = 0
        for m in markers:
            max_check = min(len(m) - 1, len(text))
            for k in range(1, max_check + 1):
                if text.endswith(m[:k]):
                    if k > hold:
                        hold = k
        return len(text) - hold

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        if not chunk or self.stopped:
            return []
        self.buf += chunk
        for sp in _SPECIAL_STOP_TOKENS:
            if sp in self.buf:
                self.buf = self.buf.split(sp, 1)[0]

        out: list[tuple[str, str]] = []
        while self.buf:
            if self.in_think:
                idx = self.buf.find(_THINK_CLOSE)
                if idx >= 0:
                    before = self.buf[:idx]
                    if before:
                        out.append(("think_delta", before))
                    self.buf = self.buf[idx + len(_THINK_CLOSE) :]
                    self.in_think = False
                    self._lstrip_after_close = True
                    continue
                cut = self._safe_prefix_len(self.buf, (_THINK_CLOSE, *_SPECIAL_STOP_TOKENS))
                if cut > 0:
                    out.append(("think_delta", self.buf[:cut]))
                    self.buf = self.buf[cut:]
                break
            else:
                if self._lstrip_after_close:
                    stripped = self.buf.lstrip("\r\n ")
                    if not stripped:
                        self.buf = ""
                        break
                    self.buf = stripped
                    self._lstrip_after_close = False
                idx = self.buf.find(_THINK_OPEN)
                stop_at = min((i for i in map(self.buf.find, self.stop_strings) if i >= 0), default=-1)
                if stop_at >= 0 and (idx < 0 or stop_at < idx):
                    if stop_at > 0:
                        out.append(("content_delta", self.buf[:stop_at]))
                    self.buf = ""
                    self.stopped = True
                    break
                if idx >= 0:
                    before = self.buf[:idx]
                    if before:
                        out.append(("content_delta", before))
                    self.buf = self.buf[idx + len(_THINK_OPEN) :]
                    self.in_think = True
                    continue
                cut = self._safe_prefix_len(self.buf, (_THINK_OPEN, *_SPECIAL_STOP_TOKENS, *self.stop_strings))
                if cut > 0:
                    out.append(("content_delta", self.buf[:cut]))
                    self.buf = self.buf[cut:]
                break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        rem = self.buf
        self.buf = ""
        for sp in _SPECIAL_STOP_TOKENS:
            rem = rem.replace(sp, "")
        if not rem:
            return []
        if self.in_think:
            return [("think_delta", rem)]
        if self._lstrip_after_close:
            rem = rem.lstrip("\r\n ")
            self._lstrip_after_close = False
            if not rem:
                return []
        return [("content_delta", rem)]


class _ReplyStream(StoppingCriteria):
    """Turns each sampled token into reply events, and ends generation on the token that completes the reply.

    Text is released as soon as its characters are complete. The streamers in transformers hold punctuation back until the
    next kanji, space or line break, which hides the opening of a Japanese line.
    """

    def __init__(self, tokenizer, splitter: ThinkContentSplitter, halt: threading.Event, stop_on_think_end: bool) -> None:
        self.events: queue.Queue[dict[str, str] | None] = queue.Queue()
        self.token_ids: list[int] = []
        self.ended = False
        self.first_text_at: float | None = None
        self._tokenizer = tokenizer
        self._splitter = splitter
        self._halt = halt
        self._stop_on_think_end = stop_on_think_end
        self._context = 0  # tokens [context, released) are decoded again so that the next piece joins them correctly
        self._released = 0

    def _put(self, pieces: list[tuple[str, str]]) -> None:
        for kind, text in pieces:
            if self._stop_on_think_end and kind == "content_delta":
                continue
            if self.first_text_at is None:
                self.first_text_at = time.perf_counter()
            self.events.put({"type": kind, "text": text})

    def _new_text(self) -> str:
        shown = self._tokenizer.decode(self.token_ids[self._context : self._released], skip_special_tokens=False)
        return self._tokenizer.decode(self.token_ids[self._context :], skip_special_tokens=False)[len(shown) :]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        self.token_ids.append(int(input_ids[0, -1]))
        text = self._new_text()
        if text and not text.endswith("\ufffd"):
            self._context, self._released = self._released, len(self.token_ids)
            self._put(self._splitter.feed(text))
            self.ended = self._splitter.stopped or (self._stop_on_think_end and not self._splitter.in_think)
        return self.ended or self._halt.is_set()

    def close(self) -> None:
        self._put(self._splitter.feed(self._new_text().rstrip("\ufffd")))
        self._put(self._splitter.flush())
        self.events.put(None)


def build_generation_prompt(
    turns: list[ChatTurn],
    tokenizer,
    enable_thinking: bool = False,
    prefill_think: str | None = None,
) -> tuple[str, bool]:
    if prefill_think is not None and prefill_think.strip():
        base = render_prompt_for_inference(turns, tokenizer, enable_thinking=True)
        return base + prefill_think.strip() + "\n</think>\n\n", False
    prompt = render_prompt_for_inference(turns, tokenizer, enable_thinking=enable_thinking)
    return prompt, bool(enable_thinking)


def _model_input_device(model: torch.nn.Module) -> torch.device:
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)
    first_p = next(model.parameters(), None)
    if first_p is not None:
        return first_p.device
    return torch.device("cpu")


def stream_chat_events(
    model: torch.nn.Module,
    tokenizer,
    turns: list[ChatTurn],
    *,
    sampling: SamplingParams | None = None,
    enable_thinking: bool = False,
    prefill_think: str | None = None,
    stop_on_think_end: bool = False,
    sidecar: EdamaEngramSidecar | None = None,
    prefix_cache: HybridPrefixCache | None = None,
    abort_event: threading.Event | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_done_stats: Any = None,
    compaction_stats: dict[str, Any] | None = None,
    safety_max_input_tokens: int | None = 8192,
    **sampling_fields: Any,
) -> Iterator[dict[str, Any]]:
    """Generate one reply as events. Sampling comes from `sampling`, from `SamplingParams` fields as keywords, or both.

    `is_cancelled` is polled while the reply is generated, so a caller without output to write can still give up.
    """
    sampling = replace(sampling or SamplingParams(), **sampling_fields)
    active_turns = turns
    active_compaction = compaction_stats
    prompt_text, start_in_think = build_generation_prompt(
        active_turns,
        tokenizer,
        enable_thinking=enable_thinking,
        prefill_think=prefill_think,
    )
    dev = _model_input_device(model)
    encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    if (
        active_compaction is None
        and safety_max_input_tokens is not None
        and int(encoded["input_ids"].shape[1]) > int(safety_max_input_tokens)
        and prefill_think is None
    ):
        comp_res = compact_rp_turns(
            active_turns,
            tokenizer,
            max_input_tokens=int(safety_max_input_tokens),
            mode="extractive",
        )
        active_turns = comp_res.turns
        active_compaction = comp_res.stats.to_dict()
        prompt_text, start_in_think = build_generation_prompt(
            active_turns,
            tokenizer,
            enable_thinking=enable_thinking,
            prefill_think=prefill_think,
        )
        encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(dev)
    prompt_len = int(input_ids.shape[1])

    stop_ids = (tokenizer.eos_token_id, *map(tokenizer.convert_tokens_to_ids, ("<|im_end|>", "<|endoftext|>")))
    eos_ids = sorted({int(i) for i in stop_ids if isinstance(i, int) and i >= 0})
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 1

    halt = _HaltEvent(abort_event)
    splitter = ThinkContentSplitter(start_in_think=start_in_think, stop_strings=sampling.stop)
    reply = _ReplyStream(tokenizer, splitter, halt, stop_on_think_end)
    max_new_tokens = max(1, int(sampling.max_new_tokens))
    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids, dtype=torch.long),
        "max_new_tokens": max_new_tokens,
        "do_sample": sampling.temperature > 0.0,
        "eos_token_id": eos_ids or None,
        "pad_token_id": pad_id,
        "use_cache": True,
        "stopping_criteria": StoppingCriteriaList([reply]),
        "logits_processor": _penalty_processors(sampling, tokenizer, prompt_len),
    }
    if sampling.temperature > 0.0:
        gen_kwargs["temperature"] = float(sampling.temperature)
        gen_kwargs["top_p"] = float(sampling.top_p)
        gen_kwargs["top_k"] = max(0, int(sampling.top_k))
        if sampling.min_p > 0.0:
            gen_kwargs["min_p"] = float(sampling.min_p)
    if float(sampling.repetition_penalty) != 1.0:
        gen_kwargs["repetition_penalty"] = float(sampling.repetition_penalty)

    gen_error: list[BaseException] = []
    kv_cache_stats: list[dict[str, Any] | None] = [None]
    t0 = time.perf_counter()

    def _run_generate() -> None:
        try:
            engram_ctx = sidecar.attach(model) if sidecar is not None else nullcontext()
            # A seeded request restores the random state afterwards, so later replies without a seed stay random.
            seeded = sampling.seed is not None
            rng_device = dev.type if dev.type in ("cuda", "mps") else "cuda"
            rng_ctx = torch.random.fork_rng(
                devices=[dev] if dev.type == "cuda" else ([0] if dev.type == "mps" else []),
                device_type=rng_device,
                enabled=seeded,
            )
            with engram_ctx, rng_ctx, torch.no_grad():
                if seeded:
                    torch.manual_seed(sampling.seed)
                if sidecar is not None:
                    sidecar.eval()
                if prefix_cache is not None and prefix_cache.config.enabled:
                    live_cache, _hit_tok, _new_tok, kv_cache_stats[0] = prefix_cache.prepare_cache(
                        model=model,
                        tokenizer=tokenizer,
                        prompt_text=prompt_text,
                        full_input_ids=input_ids,
                        sidecar=sidecar,
                        abort_event=halt,
                    )
                    if halt.is_set():
                        return
                    gen_kwargs[cache_kwarg_name(model)] = live_cache
                else:
                    if sidecar is not None:
                        sidecar.reset_state()
                    if prefix_cache is not None:
                        kv_cache_stats[0] = prefix_cache.record_bypass(prompt_len)
                if is_fast_decode_enabled():
                    fast_generate(model, model.generate, **gen_kwargs)
                else:
                    model.generate(**gen_kwargs)
        except BaseException as exc:
            gen_error.append(exc)
        finally:
            reply.close()

    future = _GEN_EXECUTOR.submit(_run_generate)
    texts = {"think_delta": "", "content_delta": ""}
    last_activity = t0
    finished = timed_out = False
    try:
        while not (finished or timed_out or halt.is_set()):
            if is_cancelled is not None and is_cancelled():
                break
            try:
                ev = reply.events.get(timeout=0.25)
            except queue.Empty:
                timed_out = time.perf_counter() - last_activity >= _IDLE_TIMEOUT_S
                continue
            if ev is None:
                finished = True
                break
            last_activity = time.perf_counter()
            texts[ev["type"]] += ev["text"]
            yield ev
    finally:
        # Also reached when the caller closes this generator. The next request must not start before this one has stopped,
        # which takes one forward pass at most. A worker that has been silent for too long is given up instead.
        if not finished:
            halt.set()
        wait([future], timeout=30.0 if timed_out else None)

    if timed_out:
        yield {
            "type": "error",
            "error": "生成がタイムアウトしました（CPUオフロード環境では build-essential / Rust の導入を推奨します）。",
        }
        return

    if gen_error:
        yield {"type": "error", "error": str(gen_error[0])}
        return

    t_end = time.perf_counter()
    elapsed = max(1e-6, t_end - t0)
    new_tokens = len(reply.token_ids)
    cut_off = new_tokens >= max_new_tokens and not reply.ended and reply.token_ids[-1] not in eos_ids
    t_first = reply.first_text_at
    if t_first is not None and new_tokens > 1 and (t_end - t_first) > 5e-3:
        decode_tok_per_s = round((new_tokens - 1) / (t_end - t_first), 2)
    else:
        decode_tok_per_s = round(new_tokens / elapsed, 2)
    peak_alloc_gib = 0.0
    peak_res_gib = 0.0
    if torch.cuda.is_available():
        peak_alloc_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
        peak_res_gib = round(torch.cuda.max_memory_reserved(0) / (1024**3), 3)

    stats = {
        "prompt_tokens": prompt_len,
        "raw_prompt_tokens": int(active_compaction["raw_prompt_tokens"]) if active_compaction else prompt_len,
        "compacted": bool(active_compaction.get("compacted", False)) if active_compaction else False,
        "evicted_turns": int(active_compaction.get("evicted_turns", 0)) if active_compaction else 0,
        "kept_turns": int(active_compaction.get("kept_turns", max(0, len(active_turns) - 1))) if active_compaction else max(0, len(active_turns) - 1),
        "summary_tokens": int(active_compaction.get("summary_tokens", 0)) if active_compaction else 0,
        "compaction": active_compaction,
        "kv_cache": kv_cache_stats[0] if kv_cache_stats[0] is not None else (prefix_cache.get_stats() if prefix_cache is not None else None),
        "completion_tokens": new_tokens,
        "elapsed_s": round(elapsed, 3),
        "ttft_s": round(t_first - t0 if t_first is not None else elapsed, 3),
        "decode_tok_per_s": decode_tok_per_s,
        "tok_per_s": round(new_tokens / elapsed, 2),
        "peak_alloc_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_res_gib,
        "finish_reason": "length" if cut_off else "stop",
        "aborted": halt.is_set(),
    }
    if callable(on_done_stats):
        on_done_stats(stats)
    yield {
        "type": "done",
        "reasoning_content": texts["think_delta"].strip(),
        "content": texts["content_delta"].strip(),
        "stats": stats,
    }


def collect_chat_completion(events: Iterator[dict[str, Any]]) -> dict[str, Any]:
    reasoning = ""
    content = ""
    stats: dict[str, Any] = {}
    for ev in events:
        if ev["type"] == "error":
            raise RuntimeError(ev["error"])
        if ev["type"] == "done":
            reasoning = ev.get("reasoning_content", "")
            content = ev.get("content", "")
            stats = ev.get("stats", {})
    return {
        "reasoning_content": reasoning,
        "content": content,
        "stats": stats,
    }


def build_novel_continuation_turns(
    system_prompt: str,
    previous_chapters: list[str],
    next_instruction: str,
    tail_chars: int = 1200,
) -> list[ChatTurn]:
    """Keep recent manuscript tail as continuation context to avoid repeating Chapter 1."""
    joined = "\n\n".join(ch.strip() for ch in previous_chapters if ch.strip())
    if not joined:
        return [
            ChatTurn(role="system", content=system_prompt),
            ChatTurn(role="user", content=next_instruction),
        ]
    excerpt = joined[-tail_chars:]
    user_text = (
        "以下はこれまでに執筆した直前の本文です。既に書いた描写や冒頭を繰り返さず、"
        "最後の文から自然に続く新しい場面だけを執筆してください。\n\n"
        f"[直前の本文（末尾抜粋）]\n{excerpt}\n\n"
        f"[続きの指示]\n{next_instruction}"
    )
    return [
        ChatTurn(role="system", content=system_prompt),
        ChatTurn(role="user", content=user_text),
    ]
