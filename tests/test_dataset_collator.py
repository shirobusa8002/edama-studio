from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from edama_ft.character_dataset import build_character_dataset, deduplicate_near_duplicates
from edama_ft.collator import SegmentTokenMemo, encode_sample_for_edama, encode_samples_batch_for_edama
from edama_ft.neon_character_kit import CharacterProfile
from edama_ft.schema import ChatTurn, TrainingSample

_SPECIAL_IDS = {"<|im_start|>": 2, "<|im_end|>": 3, "<think>": 65024, "</think>": 65025, "\n\n": 1374, "\n": 198}


class _EncodeOnlyTokenizer:
    """Emits [65025, 1374] for '</think>\\n\\n', but [65025, 198, 198] when a segment split breaks the pair."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def _ids(self, text: str) -> list[int]:
        ids: list[int] = []
        pos = 0
        while pos < len(text):
            for piece, token_id in _SPECIAL_IDS.items():
                if text.startswith(piece, pos):
                    ids.append(token_id)
                    pos += len(piece)
                    break
            else:
                ids.extend(2000 + b for b in text[pos].encode("utf-8"))
                pos += 1
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        self.encode_calls += 1
        return self._ids(text)


class _FastTokenizer(_EncodeOnlyTokenizer):
    is_fast = True

    def __init__(self) -> None:
        super().__init__()
        self.batches: list[list[str]] = []

    def __call__(self, texts: Sequence[str], add_special_tokens: bool = False) -> dict[str, list[list[int]]]:
        assert add_special_tokens is False and not isinstance(texts, str)
        self.batches.append(list(texts))
        return {"input_ids": [self._ids(t) for t in texts]}


def _rust_bytelevel_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<|im_start|>": 2, "<|im_end|>": 3, "<think>": 4, "Ċ": 198, "ĊĊ": 1374, "</think>": 65025}
    free_ids = (i for i in range(10, 100000) if i not in (198, 1374, 65025))
    for ch in pre_tokenizers.ByteLevel.alphabet():
        vocab.setdefault(ch, next(free_ids))
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(
        [AddedToken(t, special=True) for t in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _sample(sample_id: str, *turns: tuple[str, str] | tuple[str, str, str]) -> TrainingSample:
    return TrainingSample(sample_id=sample_id, source="unit", domain="rp", turns=tuple(ChatTurn(*t) for t in turns))


_SAMPLES = [
    _sample("plain", ("system", "丁寧な敬語で話す店主です。"), ("user", "こんばんは！"), ("assistant", "こんばんは、雨ですね。")),
    _sample("thinking", ("user", "星辰儀を描写して。🌙"), ("assistant", "月光が揺れた。", "焦点：\n1. 質感\n2. 静けさ")),
    _sample(
        "multi_turn",
        ("system", "一人称は「私」。"),
        ("user", "おはよう。"),
        ("assistant", "おはようございます。"),
        ("user", "星図を見せて。"),
        ("assistant", "こちらです。", "常連さんだ。"),
        ("user", "ありがとう！"),
        ("assistant", "ごゆっくり。"),
    ),
    _sample(
        "drops_oldest_pairs",
        ("system", "短い設定。"),
        ("user", "最初の質問" * 20),
        ("assistant", "最初の応答" * 20),
        ("user", "次の質問" * 12),
        ("assistant", "次の応答" * 12),
        ("user", "最後の質問です。"),
        ("assistant", "最後の応答です。"),
    ),
    _sample("reply_cut_off", ("system", "設定" * 60), ("user", "前置き" * 60), ("assistant", "短い返答。")),
    _sample("two_replies", ("system", "設定"), ("user", "質問" * 25), ("assistant", "前半" * 25), ("assistant", "後半" * 25)),
]


@pytest.mark.parametrize("make_tokenizer", [_FastTokenizer, _EncodeOnlyTokenizer, _rust_bytelevel_tokenizer])
@pytest.mark.parametrize("max_seq_len", [48, 96, 160, 512, 2048])
@pytest.mark.parametrize("supervise_all", [True, False])
def test_batch_encoding_matches_single_sample_encoding(make_tokenizer, max_seq_len: int, supervise_all: bool) -> None:
    tok = make_tokenizer()
    expected = [encode_sample_for_edama(s, tok, max_seq_len, supervise_all) for s in _SAMPLES]
    assert encode_samples_batch_for_edama(_SAMPLES, tok, max_seq_len, supervise_all) == expected


def test_batch_encoding_tokenizes_every_segment_once_in_one_call() -> None:
    tok = _FastTokenizer()
    encode_samples_batch_for_edama(_SAMPLES * 3, tok, max_seq_len=160)
    assert tok.encode_calls == 0
    assert len(tok.batches) == 1
    assert len(tok.batches[0]) == len(set(tok.batches[0]))
    assert encode_samples_batch_for_edama([], tok, max_seq_len=160) == []


def test_think_close_and_blank_line_stay_one_token_pair() -> None:
    for tok in (_FastTokenizer(), _rust_bytelevel_tokenizer()):
        plain, thinking = encode_samples_batch_for_edama(_SAMPLES[:2], tok, max_seq_len=512)
        for encoded, supervised in ((plain, False), (thinking, True)):
            at = encoded.input_ids.index(65025)
            assert encoded.input_ids[at : at + 2] == [65025, 1374]
            assert encoded.labels[at : at + 2] == ([65025, 1374] if supervised else [-100, -100])


def test_memo_encodes_unseen_text_once() -> None:
    tok = _FastTokenizer()
    memo = SegmentTokenMemo(tok)
    assert memo.encode("後から来た文") == tok._ids("後から来た文")
    assert memo.encode("後から来た文") == tok._ids("後から来た文")
    assert tok.encode_calls == 1


def _brute_force_dedup(lines: Sequence[str], threshold: float) -> list[str]:
    def grams(raw: str) -> set[str]:
        norm = " ".join(raw.split())
        return {norm[i : i + 3] for i in range(max(1, len(norm) - 2))}

    kept: list[str] = []
    for line in lines:
        g = grams(line)
        if all(len(g & grams(k)) / len(g | grams(k)) < threshold for k in kept):
            kept.append(line)
    return kept


@pytest.mark.parametrize("threshold", [0.3, 0.6, 0.75, 0.85, 0.92, 1.0])
def test_near_duplicate_filter_matches_brute_force(threshold: float) -> None:
    rng = random.Random(17)
    lines = ["", "   ", "はい", "はい", "ええ", "うん。"]
    for i in range(90):
        base = f"「第{i:03d}夜は北東の空に{rng.choice(['琥珀色', '群青色', '銀白色'])}の流星群が見えたのよ。」"
        lines.append(base)
        if i % 3 == 0:
            lines.append(base[:-2] + "ね！」")
        if i % 7 == 0:
            cut = rng.randrange(len(base))
            lines.append(base[:cut] + "あの" + base[cut:])
    rng.shuffle(lines)
    assert deduplicate_near_duplicates(lines, threshold) == _brute_force_dedup(lines, threshold)


def test_near_duplicate_filter_rejects_bad_threshold() -> None:
    for threshold in (0.0, 1.05):
        with pytest.raises(ValueError):
            deduplicate_near_duplicates(["abc"], threshold)


_PAIRS = [
    ("朝の挨拶を聞かせて", "おはようございます。今朝は港から涼しい潮風が吹いていますね。"),
    ("アールグレイの淹れ方は？", "沸騰したてのお湯で三分間じっくり蒸らすと華やかに香ります。"),
    ("天球儀はどこで手に入れたの？", "十年前に北方の航海士から譲り受けた真鍮製の品です。"),
    ("雨の日の過ごし方は？", "窓を叩く雨音を聞きながら羊皮紙の詩集をめくります。"),
    ("得意な焼き菓子は？", "焦がしバターをたっぷり使ったフィナンシェが人気ですよ。"),
    ("好きな星座は何？", "冬の空に高く昇るオリオン座を眺めるのが好きです。"),
]


def _build(tmp_path: Path, name: str, tokenizer, **kwargs) -> tuple[dict, str, str]:
    rows = ["user,assistant", *(f"{u},{a}" for u, a in _PAIRS), "前置き" * 400 + ",短い返答です。"]
    rows += [f"{u},{a[:-1]}！" for u, a in _PAIRS[:3]]
    csv_path = tmp_path / "dialogues.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    lore_path = tmp_path / "lore.json"
    edits = [{"prompt": f"セリナの{k}は？", "answer": f"私の{k}は{v}です。"} for k, v in (("店", "琥珀堂"), ("日課", "星図磨き"), ("好物", "紅茶"))]
    lore_path.write_text(json.dumps({"character_name": "セリナ", "edits": edits}, ensure_ascii=False), encoding="utf-8")
    profile = CharacterProfile(
        name="セリナ",
        role_title="古書店の店主",
        first_person="私",
        second_person="あなた",
        personality="穏やか",
        speech_style="ですます調",
        worldview_and_backstory="港町で古書店を営む。",
        lore_facts=({"prompt": "お店の名前は？", "answer": "琥珀堂です。"},),
    )
    out = tmp_path / name
    report = build_character_dataset(
        [csv_path], out, profile=profile, tokenizer=tokenizer, lore_json_path=lore_path, max_seq_len=900, **kwargs
    )
    return report, (out / "char_train.jsonl").read_text("utf-8"), (out / "char_val.jsonl").read_text("utf-8")


def test_character_dataset_is_identical_with_and_without_batch_tokenizer(tmp_path: Path) -> None:
    fast = _FastTokenizer()
    fast_report, *fast_files = _build(tmp_path, "fast", fast)
    slow_report, *slow_files = _build(tmp_path, "slow", _EncodeOnlyTokenizer())
    assert fast_files == slow_files
    assert fast_report["token_stats"] == slow_report["token_stats"]
    assert fast_report["tokenizer_dropped"] == 1
    assert fast_report["near_duplicates_dropped"] == 0
    assert len(fast.batches) == 1


def test_character_dataset_near_duplicate_option(tmp_path: Path) -> None:
    plain, *_ = _build(tmp_path, "plain", _FastTokenizer())
    filtered, *_ = _build(tmp_path, "filtered", _FastTokenizer(), near_dup_threshold=0.85)
    assert filtered["near_duplicates_dropped"] == 3
    assert filtered["total_valid"] == plain["total_valid"] - 3
