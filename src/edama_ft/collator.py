from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch

from edama_ft.schema import ChatTurn, TrainingSample

DEFAULT_SYSTEM_PROMPT = "You are edama, a language model developed by Third Intelligence."


@dataclass(frozen=True)
class EncodedSample:
    input_ids: list[int]
    labels: list[int]


def _normalize_turns(turns: Sequence[ChatTurn]) -> list[ChatTurn]:
    result = list(turns)
    for idx, turn in enumerate(result):
        if turn.role == "system" and idx != 0:
            raise ValueError(f"System message must be at index 0, got index {idx}.")
    if result[0].role != "system":
        result.insert(0, ChatTurn(role="system", content=DEFAULT_SYSTEM_PROMPT))
    return result


def _turn_segment_texts(
    turns: Sequence[ChatTurn],
    supervise_all_assistant_turns: bool,
) -> list[tuple[str, bool]] | None:
    last_user_idx = -1
    for i in range(len(turns) - 1, -1, -1):
        if turns[i].role == "user":
            last_user_idx = i
            break
    if last_user_idx < 0:
        return None

    segments: list[tuple[str, bool]] = []
    for idx, turn in enumerate(turns):
        content = turn.content.strip()
        if turn.role == "system":
            segments.append((f"<|im_start|>system\n{content}<|im_end|>\n", False))
        elif turn.role == "user":
            segments.append((f"<|im_start|>user\n{content}<|im_end|>\n", False))
        elif turn.role == "assistant":
            reasoning = turn.reasoning_content.strip()
            if idx > last_user_idx:
                if reasoning:
                    # Match apply_chat_template(..., enable_thinking=True) boundary tokenization exactly.
                    prefix = "<|im_start|>assistant\n<think>\n"
                    body = f"{reasoning}\n</think>\n\n{content}<|im_end|>"
                else:
                    # Keep </think>\n\n inside one unsupervised segment so GPT-2 ByteLevel emits [65025, 1374].
                    prefix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    body = f"{content}<|im_end|>"
                supervise = True
            else:
                prefix = "<|im_start|>assistant\n"
                body = f"{content}<|im_end|>"
                supervise = supervise_all_assistant_turns
            segments.append((prefix, False))
            segments.append((body, supervise))
            if idx < len(turns) - 1:
                segments.append(("\n", False))
    return segments


def encode_sample_for_edama(
    sample: TrainingSample,
    tokenizer,
    max_seq_len: int,
    supervise_all_assistant_turns: bool = True,
) -> EncodedSample | None:
    """Encode a sample matching edama-petit-0.1-31b-a3b generation prompt token boundaries."""
    turns = _normalize_turns(sample.turns)
    while True:
        segment_texts = _turn_segment_texts(turns, supervise_all_assistant_turns)
        if segment_texts is None:
            return None
        segments = [(tokenizer.encode(text, add_special_tokens=False), sup) for text, sup in segment_texts]
        total_len = sum(len(s) for s, _ in segments)
        if total_len <= max_seq_len or len(turns) <= 3:
            break
        # Drop earliest (user, assistant) pair after system so the final turn and <|im_end|> survive.
        if turns[1].role == "user" and turns[2].role == "assistant":
            turns = [turns[0]] + turns[3:]
        else:
            break

    input_ids: list[int] = []
    labels: list[int] = []
    for seg_ids, is_supervised in segments:
        if not seg_ids:
            continue
        if len(input_ids) + len(seg_ids) > max_seq_len:
            remain = max_seq_len - len(input_ids)
            if remain <= 0:
                break
            input_ids.extend(seg_ids[:remain])
            labels.extend(seg_ids[:remain] if is_supervised else [-100] * remain)
            break
        input_ids.extend(seg_ids)
        labels.extend(seg_ids if is_supervised else [-100] * len(seg_ids))

    if not any(lbl != -100 for lbl in labels):
        return None
    return EncodedSample(input_ids=input_ids, labels=labels)


class SegmentTokenMemo:
    """Tokenizer facade that serves ChatML segments from one batched fast-tokenizer call.

    `encode_sample_for_edama` still tokenizes segment by segment, so token boundaries cannot drift.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._ids: dict[str, list[int]] = {}

    def prime(self, turn_lists: Iterable[Sequence[ChatTurn]]) -> None:
        # Slow tokenizers loop in Python either way, so only the Rust backend gains from batching.
        if not getattr(self._tokenizer, "is_fast", False):
            return
        texts: dict[str, None] = {}
        for turns in turn_lists:
            for text, _ in _turn_segment_texts(_normalize_turns(turns), True) or ():
                if text not in self._ids:
                    texts[text] = None
        if texts:
            batch = list(texts)
            self._ids.update(zip(batch, self._tokenizer(batch, add_special_tokens=False)["input_ids"]))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            return self._tokenizer.encode(text, add_special_tokens=True)
        ids = self._ids.get(text)
        if ids is None:
            ids = self._ids[text] = self._tokenizer.encode(text, add_special_tokens=False)
        return ids


def encode_samples_batch_for_edama(
    samples: Sequence[TrainingSample],
    tokenizer: Any,
    max_seq_len: int,
    supervise_all_assistant_turns: bool = True,
) -> list[EncodedSample | None]:
    memo = SegmentTokenMemo(tokenizer)
    memo.prime(sample.turns for sample in samples)
    return [encode_sample_for_edama(s, memo, max_seq_len, supervise_all_assistant_turns) for s in samples]


def collate_encoded_batch(
    batch: Sequence[EncodedSample],
    pad_token_id: int = 1,
    pad_to_multiple_of: int = 128,
) -> dict[str, torch.Tensor]:
    max_len = max(len(x.input_ids) for x in batch)
    if pad_to_multiple_of > 1:
        remainder = max_len % pad_to_multiple_of
        if remainder != 0:
            max_len += pad_to_multiple_of - remainder

    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for row_idx, item in enumerate(batch):
        length = len(item.input_ids)
        input_ids[row_idx, :length] = torch.tensor(item.input_ids, dtype=torch.long)
        attention_mask[row_idx, :length] = 1
        labels[row_idx, :length] = torch.tensor(item.labels, dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def render_prompt_for_inference(
    turns: Sequence[ChatTurn],
    tokenizer,
    enable_thinking: bool = False,
) -> str:
    msgs = [t.to_dict() for t in turns]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    norm = _normalize_turns(turns)
    parts = [f"<|im_start|>{t.role}\n{t.content.strip()}<|im_end|>\n" for t in norm]
    suffix = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
    return "".join(parts) + "<|im_start|>assistant\n" + suffix
