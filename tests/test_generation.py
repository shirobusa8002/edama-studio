"""Sampling parameters, stop handling, streaming and cancellation of local generation."""

from __future__ import annotations

import threading
import time

import pytest
import torch
from test_kv_cache import _build_tiny_hybrid_model, _CacheTok

from edama_ft.schema import ChatTurn
from edama_studio import generation
from edama_studio.generation import SamplingParams, ThinkContentSplitter, stream_chat_events
from edama_studio.kv_cache import HybridPrefixCache

TURNS = [ChatTurn(role="system", content="私は店主。"), ChatTurn(role="user", content="雨の夜の話をして。")]


@pytest.fixture(scope="module")
def tok() -> _CacheTok:
    return _CacheTok()


@pytest.fixture(scope="module")
def model(tok: _CacheTok):
    return _build_tiny_hybrid_model(len(tok))


def _run(model, tok, **kwargs) -> tuple[str, dict]:
    events = list(stream_chat_events(model, tok, TURNS, **{"max_new_tokens": 24, "temperature": 0.0, **kwargs}))
    assert events[-1]["type"] == "done", events[-1]
    return "".join(ev["text"] for ev in events[:-1]), events[-1]["stats"]


def test_request_fields_and_their_defaults() -> None:
    assert SamplingParams.from_request({}, max_new_tokens=280) == SamplingParams(max_new_tokens=280)
    body = {
        "max_tokens": 64, "temperature": 0, "top_p": None, "stop": ["\n客:", ""], "seed": 7,
        "extra_body": {"min_p": 0.05, "dry_multiplier": 0.5, "temperature": 1.5},
    }
    params = SamplingParams.from_request(body, top_p=0.9)
    assert (params.max_new_tokens, params.temperature, params.top_p) == (64, 0.0, 0.9)
    assert (params.stop, params.seed, params.min_p, params.dry_multiplier) == (("\n客:",), 7, 0.05, 0.5)
    unset = SamplingParams.from_request({"max_tokens": -1, "max_completion_tokens": None, "stop": "。", "seed": -1})
    assert (unset.max_new_tokens, unset.stop, unset.seed) == (512, ("。",), None)


def test_splitter_stops_in_the_reply_but_not_while_thinking() -> None:
    splitter = ThinkContentSplitter(start_in_think=True, stop_strings=("客:",))
    pieces = [p for chunk in ("客: を考える</thi", "nk>\n\nいらっしゃい。\n", "客", ": 続き", "無視") for p in splitter.feed(chunk)]
    assert "".join(t for kind, t in pieces if kind == "think_delta") == "客: を考える"
    assert "".join(t for kind, t in pieces if kind == "content_delta") == "いらっしゃい。\n"
    assert splitter.stopped and splitter.flush() == []

    unfinished = ThinkContentSplitter(start_in_think=False, stop_strings=("客:",))
    assert unfinished.feed("お客") == [("content_delta", "お")]
    assert unfinished.flush() == [("content_delta", "客")]


def test_stop_string_ends_generation_on_its_last_token(model, tok) -> None:
    full, stats = _run(model, tok)
    assert stats["finish_reason"] == "length" and stats["completion_tokens"] == 24
    stop = full[9:11]
    cut = full.index(stop)
    text, stats = _run(model, tok, stop=(stop,))
    assert text == full[:cut]
    assert stats["completion_tokens"] == cut + len(stop)  # this tokenizer has one token per character
    assert stats["finish_reason"] == "stop" and not stats["aborted"]


def test_every_end_token_ends_the_reply(tok) -> None:
    ended = _build_tiny_hybrid_model(len(tok))
    ended.lm_head.weight.data.zero_()
    for token in ("<|endoftext|>", "<|im_end|>"):
        bias = torch.zeros(len(tok))
        bias[tok.convert_tokens_to_ids(token)] = 1.0
        hook = ended.lm_head.register_forward_hook(lambda _m, _a, out, bias=bias: out + bias)
        text, stats = _run(ended, tok)
        hook.remove()
        assert (text, stats["completion_tokens"], stats["finish_reason"]) == ("", 1, "stop"), token


def test_seed_repeats_a_reply_and_leaves_the_global_random_state_alone(model, tok) -> None:
    sampling = SamplingParams(max_new_tokens=16, temperature=1.2, top_k=0, top_p=1.0)
    before = torch.random.get_rng_state()
    first, _ = _run(model, tok, sampling=sampling, seed=7, **{"max_new_tokens": 16, "temperature": 1.2})
    assert torch.equal(torch.random.get_rng_state(), before)
    again, _ = _run(model, tok, sampling=sampling, seed=7, **{"max_new_tokens": 16, "temperature": 1.2})
    other, _ = _run(model, tok, sampling=sampling, seed=8, **{"max_new_tokens": 16, "temperature": 1.2})
    assert first == again != other


def test_text_is_released_character_by_character() -> None:
    class Bytes:
        def decode(self, ids, skip_special_tokens=False):
            return bytes(ids).decode("utf-8", errors="replace")

    def feed(data: bytes) -> list[str]:
        stream = generation._ReplyStream(Bytes(), ThinkContentSplitter(False), threading.Event(), stop_on_think_end=False)
        for i in range(len(data)):
            assert not stream(torch.tensor([list(data[: i + 1])]), None)
        stream.close()
        return [ev["text"] for ev in iter(stream.events.get, None)]

    assert feed("「ふふ🍵」\nはい".encode()) == list("「ふふ🍵」\nはい")
    assert feed("鍵".encode() + "鍵".encode()[:2]) == ["鍵"]  # cut off inside a character


def test_presence_and_frequency_count_the_reply_only() -> None:
    processor = generation._PresenceFrequencyPenalty(presence=0.5, frequency=0.25, prompt_len=2)
    scores = processor(torch.tensor([[1, 1, 3, 4, 3]]), torch.zeros(1, 6))
    assert scores.tolist() == [[0.0, 0.0, 0.0, -1.0, -0.75, 0.0]]


def test_dry_penalises_repeated_phrases_but_not_dialogue_structure() -> None:
    class Letters:
        text = "あいうえお「」\n"

        def __len__(self) -> int:
            return len(self.text)

        def batch_decode(self, rows):
            return [self.text[row[0]] for row in rows]

    params = SamplingParams(dry_multiplier=1.0, dry_base=2.0, dry_allowed_length=2)
    dry = generation._DryPenalty(params, generation._dry_breaker_ids(Letters()))

    def penalties(text: str) -> dict[str, float]:
        ids = [Letters.text.index(c) for c in text]
        scores = dry(torch.tensor([ids]), torch.zeros(1, len(Letters.text)))[0]
        return {Letters.text[i]: -scores[i].item() for i in scores.nonzero().flatten().tolist()}

    assert penalties("あいうえおあいう") == {"え": 2.0}  # three matching tokens, one above the allowed length
    assert penalties("あいうえおう") == {}
    assert penalties("「あい」\n「うえ」\n「") == {}


def test_cancelling_stops_the_worker_before_the_generator_returns(model, tok) -> None:
    polls = iter([False, False, True])
    events = list(stream_chat_events(model, tok, TURNS, max_new_tokens=4000, temperature=0.0, is_cancelled=lambda: next(polls)))
    assert events[-1]["stats"]["aborted"] and events[-1]["stats"]["completion_tokens"] < 200

    stream = stream_chat_events(model, tok, TURNS, max_new_tokens=4000, temperature=0.0, prefix_cache=HybridPrefixCache())
    assert next(stream)["type"] == "content_delta"
    stream.close()
    started = time.perf_counter()
    generation._GEN_EXECUTOR.submit(lambda: None).result(timeout=5)
    assert time.perf_counter() - started < 1.0
