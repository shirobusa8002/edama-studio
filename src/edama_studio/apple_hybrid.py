"""Apple Silicon scheduling for Edama GGUF. Core ML decides actual device use."""
from __future__ import annotations

import hashlib
import platform
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable

MODES = ("standard", "auto", "metal", "cpu_gpu", "gpu_ane", "cpu_gpu_ane")
ANE_MODES = ("gpu_ane", "cpu_gpu_ane")
CPU_MODES = ("cpu_gpu", "cpu_gpu_ane")


def prepare_experts(path: Path, root: Path, progress: Callable[[str], None]) -> tuple[Path, int]:
    """Compile only the two shared Q8_0 matrices per layer. Never expand routed weights."""
    import coremltools as ct
    import torch
    from gguf import GGUFReader, GGMLQuantizationType, dequantize
    from edama_studio.ane import _compile_shared_expert, check_ane_requirements

    check_ane_requirements()
    reader = GGUFReader(path)
    arch = reader.get_field("general.architecture")
    if not arch or arch.contents() != "nemotron_h_moe" or reader.get_field("split.count"):
        raise ValueError("ANE は単一ファイルの Nemotron-H MoE GGUF に対応しています。")
    tensors = {t.name: t for t in reader.tensors}
    pairs = {}
    digest = hashlib.sha256(f"shared-v1/{platform.mac_ver()[0]}/{ct.__version__}".encode())
    for name, up in tensors.items():
        match = re.fullmatch(r"blk\.(\d+)\.ffn_up_shexp\.weight", name)
        if not match:
            continue
        down = tensors.get(name.replace("up_shexp", "down_shexp"))
        if (down is None or tuple(up.shape) != (2688, 3712) or tuple(down.shape) != (3712, 2688)
                or any(t.tensor_type != GGMLQuantizationType.Q8_0 for t in (up, down))):
            raise ValueError("共有 Expert が対応形式（2688 × 3712、Q8_0）ではありません。")
        pairs[int(match[1])] = (up, down)
        digest.update(name.encode())
        digest.update(up.data)
        digest.update(down.data)
    if not pairs:
        raise ValueError("対応する共有 Expert がありません。")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    cache = root / digest.hexdigest()
    if all((cache / f"{i}.mlmodelc").is_dir() for i in pairs):
        return cache, len(pairs)

    def linear(tensor):
        matrix = torch.from_numpy(dequantize(tensor.data, tensor.tensor_type))
        layer = torch.nn.Linear(*tensor.shape.tolist(), bias=False, device="meta")
        layer.weight = torch.nn.Parameter(matrix, requires_grad=False)
        return layer

    with tempfile.TemporaryDirectory(dir=root) as staging:
        compiled = Path(staging) / "compiled"
        compiled.mkdir()
        for count, (index, (up, down)) in enumerate(pairs.items(), 1):
            progress(f"Core ML 共有 Expert を準備中 {count}/{len(pairs)}")
            with tempfile.TemporaryDirectory(dir=staging) as tmp:
                model, _ = _compile_shared_expert(linear(up), linear(down), Path(tmp) / "expert.mlpackage")
                shutil.copytree(model.get_compiled_model_path(), compiled / f"{index}.mlmodelc")
                del model
        compiled.rename(cache)
    return cache, len(pairs)


def validate_options(mode: str, layers: int, cpu_only: bool) -> None:
    if mode not in MODES:
        raise ValueError("不明な Apple Silicon 実行モードです。")
    if mode == "standard":
        return
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Apple Silicon 搭載 Mac が必要です。")
    if cpu_only:
        raise ValueError("Apple Silicon Hybrid Engine と「CPU のみ」は併用できません。")
    if type(layers) is not int or not 1 <= layers <= 52:
        raise ValueError("CPU 分担の対象は先頭 1～52 層で指定してください。")


def select_mode(scores: dict[str, float]) -> str:
    if not scores:
        raise RuntimeError("利用できる Apple Silicon 実行モードがありません。")
    best = max(scores, key=scores.get)
    # Avoid paying for another backend when the gap is within measurement noise.
    if "metal" in scores and scores[best] <= scores["metal"] * 1.05:
        return "metal"
    return best


def launch(binary: Path, model: Path, threads: int | None, mode: str, layers: int,
           cache: Path, publish: Callable[[dict], None]):
    from edama_studio.gguf import GGUFServer

    worker = binary.with_name("llama-hybrid")
    scores, errors = {}, {}
    prepared = None
    planned = 0

    def update(message: str, selected: str | None = None):
        publish({"requested": mode, "selected": selected, "message": message,
                 "cpu_moe_prefix": layers if selected in CPU_MODES else 0,
                 "planned_layers": planned if selected in ANE_MODES else 0,
                 "scores": dict(scores), "errors": dict(errors)})

    def start(candidate):
        nonlocal prepared, planned
        use_ane = candidate in ANE_MODES
        if use_ane and prepared is None:
            if not worker.is_file():
                raise RuntimeError("llama-hybrid がありません。Mac 版を再ビルドしてください。")
            update("GGUF の共有 Expert を確認中")
            prepared, planned = prepare_experts(model, cache, update)
        update(f"{candidate} を読み込み中")
        return GGUFServer(worker if use_ane else binary, model, cpu_only=False, threads=threads,
                          cpu_moe_layers=layers if candidate in CPU_MODES else 0,
                          experts=prepared if use_ane else None)

    if mode == "auto":
        for candidate in ("metal", "cpu_gpu", "gpu_ane", "cpu_gpu_ane"):
            if candidate == "cpu_gpu_ane" and "gpu_ane" in errors and prepared is None:
                errors[candidate] = errors["gpu_ane"]
                continue
            try:
                server = start(candidate)
                try:
                    update(f"{candidate} の生成速度を測定中")
                    speed = server.benchmark()
                    if candidate in ANE_MODES:
                        stats = server.expert_stats()
                        if (not stats.get("predictions") or stats.get("fallbacks")
                                or stats.get("loaded_layers") != planned):
                            raise RuntimeError("共有 Expert の Core ML 実行を確認できませんでした。")
                    scores[candidate] = speed
                finally:
                    server.close()
            except Exception as exc:
                errors[candidate] = str(exc)
        update("比較完了")
        selected = select_mode(scores)
    else:
        selected = mode
    server = start(selected)
    if selected in ANE_MODES and server.expert_stats().get("loaded_layers") != planned:
        server.close()
        raise RuntimeError("Core ML 共有 Expert の準備に失敗しました。標準モードをお試しください。")
    update("準備完了", selected)
    return server
