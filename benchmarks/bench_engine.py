"""Measure what a user waits for, on one GPU limited to the memory of a small card.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python benchmarks/bench_engine.py --out result.json

Every number comes from the public API with the default settings of the studio. Replies are greedy, so two versions of the
engine can be compared by their text as well as by their speed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import threading
import time

import psutil
import torch

from edama_ft.schema import ChatTurn
from edama_studio.generation import stream_chat_events
from edama_studio.presets import get_preset
from edama_studio.runtime import RuntimeManager

GIB = 1024**3
SYSTEM = ChatTurn("system", "あなたは港町の古書店「琥珀堂」の店主セリナです。一人称は「私」、落ち着いた敬語混じりで話してください。")
SMALL_TALK = (
    ("灯台の鍵はどこ？", "鍵は帳場の右の引き出しです。金曜の夜までにお返しくださいね。"),
    ("懐中時計は直った？", "ええ、銀の懐中時計は歯車を替えて、今は正確に動いています。"),
    ("北の灯台には誰がいるの？", "老いた灯台守のガレスさんが一人で暮らしています。少し耳が遠いので、大きな声で。"),
    ("雨はいつ止む？", "明け方には止むでしょう。それまで奥の長椅子で休んでいってください。"),
)


class Bench:
    def __init__(self, model_ref: str, budget_gib: float) -> None:
        self.step_ends: list[float] = []
        self.manager = RuntimeManager(work_dir=tempfile.mkdtemp())
        ram_before = psutil.virtual_memory().available
        start = time.perf_counter()
        self.manager.load_model(model_ref, vram_budget_gib=budget_gib)
        self.manager.switch_adapters(engram_path=self.manager._detect_default_base_engram_dir())
        self.load = {
            "seconds": round(time.perf_counter() - start, 1),
            "ram_gib": round((ram_before - psutil.virtual_memory().available) / GIB, 2),
        }
        self.manager.model.lm_head.register_forward_hook(lambda *_: self.step_ends.append(time.perf_counter()))

    def reply(self, turns: list[ChatTurn], max_new_tokens: int, enable_thinking: bool = False) -> tuple[str, dict]:
        self.step_ends.clear()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        first_text = None
        manager = self.manager
        for event in stream_chat_events(
            manager.model, manager.tokenizer, turns, enable_thinking=enable_thinking, max_new_tokens=max_new_tokens,
            temperature=0.0, sidecar=manager.sidecar, prefix_cache=manager.prefix_cache, abort_event=threading.Event(),
        ):
            if event["type"] == "error":
                raise RuntimeError(event["error"])
            if first_text is None and event.get("text"):
                first_text = time.perf_counter() - start
        stats = event["stats"]
        # The last steps are plain decoding. Their median ignores short pauses caused by other programs.
        ends = self.step_ends[-stats["completion_tokens"] :]
        steps = [b - a for a, b in zip(ends, ends[1:])]
        result = {
            "prompt_tokens": stats["prompt_tokens"],
            "new_prompt_tokens": stats["kv_cache"]["prefill_new_tokens"],
            "first_text_s": round(first_text, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 2),
        }
        if len(steps) >= 16:
            result["decode_tok_per_s"] = round(1.0 / statistics.median(steps), 2)
        return event["content"] or event["reasoning_content"], result


def run(model_ref: str, budget_gib: float) -> dict:
    bench = Bench(model_ref, budget_gib)
    results: dict = {"load": bench.load}
    texts: dict[str, str] = {}

    def measure(name: str, turns: list[ChatTurn], tokens: int, **kwargs) -> str:
        texts[name], results[name] = bench.reply(turns, tokens, **kwargs)
        print(f"{name:13} {results[name]}", flush=True)
        return texts[name]

    rain = [SYSTEM, ChatTurn("user", "雨の夜ですね。温かいお茶でも飲みながら、今夜の気分を聞かせてください。")]
    measure("first_reply", rain, 32)
    bench.manager.clear_kv_cache()
    measure("short_prompt", rain, 32)
    measure("decode", [SYSTEM, ChatTurn("user", "北の灯台に伝わる昔話を、起承転結を考えて聞かせてください。")], 96, enable_thinking=True)

    history = [SYSTEM]
    for day in range(1, 23):
        question, answer = SMALL_TALK[day % 4]
        history += [ChatTurn("user", f"（{day}日目）{question}"), ChatTurn("assistant", f"{answer}ところで、{day}冊目の星図も棚に戻しておきましたよ。")]
    turns = [*history, ChatTurn("user", "灯台の鍵の場所と、返す約束の日をもう一度教えて。")]
    answer = measure("long_prompt", turns, 48)
    turns += [ChatTurn("assistant", answer), ChatTurn("user", "ありがとう。ガレスさんに会うときの注意は？")]
    measure("next_turn", turns, 48)
    measure("retry", turns, 48)

    hybrid = bench.manager.hybrid_info
    results["engine"] = {k: hybrid[k] for k in ("backend", "gpu_moe_layers", "cpu_moe_layers", "max_cpu_batch_tokens")}
    results["texts"] = texts
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=get_preset("rp-ternary").hf_repo_id)
    parser.add_argument("--vram-budget-gib", type=float, default=7.3)
    parser.add_argument("--vram-cap-gib", type=float, default=8.0, help="Hard limit that stands in for a small card.")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise SystemExit("Select one GPU with CUDA_VISIBLE_DEVICES.")
    torch.cuda.set_per_process_memory_fraction(args.vram_cap_gib * GIB / torch.cuda.get_device_properties(0).total_memory, 0)
    results = run(args.model, args.vram_budget_gib)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
