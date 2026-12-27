"""CPU-only regression tests for opt-in local INT4 cache in compact_moe."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from test_cpu_moe_kernel import _tiny_cfg
from transformers import NemotronHForCausalLM

from edama_ft import int4_cache
from edama_ft.compact_moe import (
    FP32_STRICT_SUFFIXES,
    Int4NemotronHExperts,
    _list_checkpoint_shards,
    _set_nested_tensor,
    load_compact_edama_model,
)

MOE_LAYER = 1


def _tiny_model(*, seed: int = 2, tie_word_embeddings: bool = False, dtype: torch.dtype = torch.bfloat16) -> NemotronHForCausalLM:
    torch.manual_seed(seed)
    cfg = _tiny_cfg()
    cfg.tie_word_embeddings = tie_word_embeddings
    return NemotronHForCausalLM(cfg).to(dtype).eval()


def _save_tiny_checkpoint(
    model_dir: Path,
    *,
    seed: int = 2,
    tie_word_embeddings: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> NemotronHForCausalLM:
    model = _tiny_model(seed=seed, tie_word_embeddings=tie_word_embeddings, dtype=dtype)
    model.save_pretrained(model_dir, max_shard_size="300KB")
    return model


def _logits(model: NemotronHForCausalLM) -> torch.Tensor:
    ids = torch.arange(16, device="cpu").unsqueeze(0)
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits.float().cpu()


def _assert_models_bit_identical(a: NemotronHForCausalLM, b: NemotronHForCausalLM) -> None:
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa.keys()) == set(sb.keys())
    for key in sa:
        assert sa[key].dtype == sb[key].dtype, key
        assert sa[key].shape == sb[key].shape, key
        assert torch.equal(sa[key].cpu(), sb[key].cpu()), key


def _find_single_entry_dir(cache_root: Path) -> Path:
    entries = [p for p in cache_root.iterdir() if p.is_dir() and not p.name.startswith(".staging.")]
    assert len(entries) == 1
    return entries[0]


def _rewrite_shard_and_manifest(entry_dir: Path, shard_name: str, tensors: dict[str, torch.Tensor]) -> None:
    shard_path = entry_dir / shard_name
    save_file(tensors, str(shard_path), metadata={"format": int4_cache.CACHE_FORMAT})
    manifest_path = entry_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rec in manifest["files"]:
        if rec["name"] == shard_name:
            rec["size"] = int(shard_path.stat().st_size)
            rec["tensors"] = {k: int4_cache._tensor_sha256(t) for k, t in tensors.items()}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_default_off_and_ignores_model_dir_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir)
    # Plant a poisoned PR-1 style cache inside model_dir; it must be ignored.
    poisoned = model_dir / ".edama_int4_g64_cache"
    poisoned.mkdir()
    (poisoned / "manifest.json").write_text('{"poisoned": true}', encoding="utf-8")
    (poisoned / "weights.bin").write_bytes(b"corrupt")

    monkeypatch.delenv("EDAMA_INT4_CACHE", raising=False)
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)

    loaded = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert loaded._compact_moe_info["int4_cache_enabled"] is False
    assert loaded._compact_moe_info["loaded_from_int4_cache"] is False
    assert not cache_root.exists()


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_opt_in_round_trip_no_model_dir_pollution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tie_word_embeddings: bool,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, tie_word_embeddings=tie_word_embeddings)
    before_files = sorted(p.relative_to(model_dir).as_posix() for p in model_dir.rglob("*"))

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)

    first = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert first._compact_moe_info["int4_cache_enabled"] is True
    assert first._compact_moe_info["loaded_from_int4_cache"] is False
    assert sorted(p.relative_to(model_dir).as_posix() for p in model_dir.rglob("*")) == before_files

    entry_dir = _find_single_entry_dir(cache_root)
    assert (entry_dir / "manifest.json").is_file()
    assert (entry_dir / f"expert_L{MOE_LAYER}.safetensors").is_file()

    second = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert second._compact_moe_info["loaded_from_int4_cache"] is True
    _assert_models_bit_identical(first, second)
    assert torch.equal(_logits(first), _logits(second))
    assert all(not p.requires_grad for p in second.parameters())
    assert second.model.layers[MOE_LAYER].mixer.experts.up_packed.device.type == "cpu"
    assert not second.model.layers[MOE_LAYER].mixer.experts.up_packed.is_pinned()


def test_invalidation_on_group_size_dtype_and_shard_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, seed=2, dtype=torch.bfloat16)

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)

    g64_a = load_compact_edama_model(str(model_dir), group_size=64, compute_device="cpu")
    assert g64_a._compact_moe_info["loaded_from_int4_cache"] is False

    # Changing group_size misses the g64 cache and keeps both entries separate.
    g32_a = load_compact_edama_model(str(model_dir), group_size=32, compute_device="cpu")
    assert g32_a._compact_moe_info["loaded_from_int4_cache"] is False
    assert g32_a.model.layers[MOE_LAYER].mixer.experts.group_size == 32
    assert len([p for p in cache_root.iterdir() if p.is_dir()]) == 2

    # Reloading group_size=64 still hits its own cache entry.
    g64_b = load_compact_edama_model(str(model_dir), group_size=64, compute_device="cpu")
    assert g64_b._compact_moe_info["loaded_from_int4_cache"] is True
    _assert_models_bit_identical(g64_a, g64_b)

    # Changing source shard dtype from BF16 to FP16 invalidates the cache.
    for old in model_dir.glob("model*.safetensors*"):
        old.unlink()
    _save_tiny_checkpoint(model_dir, seed=2, dtype=torch.float16)
    fp16_loaded = load_compact_edama_model(str(model_dir), group_size=64, compute_device="cpu")
    assert fp16_loaded._compact_moe_info["loaded_from_int4_cache"] is False

    # Changing shard tensor values invalidates the cache.
    for old in model_dir.glob("model*.safetensors*"):
        old.unlink()
    _save_tiny_checkpoint(model_dir, seed=99, dtype=torch.float16)
    updated = load_compact_edama_model(str(model_dir), group_size=64, compute_device="cpu")
    assert updated._compact_moe_info["loaded_from_int4_cache"] is False
    assert not torch.equal(updated.model.embeddings.weight, fp16_loaded.model.embeddings.weight)


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "truncated_shard",
        "extra_trailing_byte",
        "flip_expert_payload_byte",
        "flip_dense_payload_byte",
        "missing_expert_scales",
        "wrong_shape",
        "wrong_dtype",
        "unknown_key",
        "path_traversal",
        "bad_schema_version",
    ],
)
def test_corrupt_or_tampered_cache_falls_back_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper_kind: str,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, seed=5)

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)

    baseline = load_compact_edama_model(str(model_dir), compute_device="cpu")
    entry_dir = _find_single_entry_dir(cache_root)
    expert_shard = f"expert_L{MOE_LAYER}.safetensors"
    dense_shard = "dense_0000.safetensors"
    manifest_path = entry_dir / "manifest.json"

    if tamper_kind == "truncated_shard":
        p = entry_dir / expert_shard
        p.write_bytes(p.read_bytes()[:-1])
    elif tamper_kind == "extra_trailing_byte":
        p = entry_dir / expert_shard
        p.write_bytes(p.read_bytes() + b"\x00")
    elif tamper_kind == "flip_expert_payload_byte":
        p = entry_dir / expert_shard
        buf = bytearray(p.read_bytes())
        buf[-8] ^= 0xFF
        p.write_bytes(bytes(buf))
    elif tamper_kind == "flip_dense_payload_byte":
        p = entry_dir / dense_shard
        buf = bytearray(p.read_bytes())
        buf[-8] ^= 0xFF
        p.write_bytes(bytes(buf))
    elif tamper_kind == "missing_expert_scales":
        with safe_open(str(entry_dir / expert_shard), framework="pt", device="cpu") as fh:
            tensors = {k: fh.get_tensor(k) for k in fh.keys() if not k.endswith(".up_scales")}
        _rewrite_shard_and_manifest(entry_dir, expert_shard, tensors)
    elif tamper_kind == "wrong_shape":
        with safe_open(str(entry_dir / expert_shard), framework="pt", device="cpu") as fh:
            tensors = {k: fh.get_tensor(k) for k in fh.keys()}
        target_key = f"model.layers.{MOE_LAYER}.mixer.experts.up_scales"
        tensors[target_key] = torch.ones((1,), dtype=torch.bfloat16)
        _rewrite_shard_and_manifest(entry_dir, expert_shard, tensors)
    elif tamper_kind == "wrong_dtype":
        with safe_open(str(entry_dir / expert_shard), framework="pt", device="cpu") as fh:
            tensors = {k: fh.get_tensor(k) for k in fh.keys()}
        target_key = f"model.layers.{MOE_LAYER}.mixer.experts.up_scales"
        tensors[target_key] = tensors[target_key].to(torch.float32)
        _rewrite_shard_and_manifest(entry_dir, expert_shard, tensors)
    elif tamper_kind == "unknown_key":
        with safe_open(str(entry_dir / expert_shard), framework="pt", device="cpu") as fh:
            tensors = {k: fh.get_tensor(k) for k in fh.keys()}
        tensors["__class__.evil"] = torch.zeros((1,), dtype=torch.uint8)
        _rewrite_shard_and_manifest(entry_dir, expert_shard, tensors)
    elif tamper_kind == "path_traversal":
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["files"][0]["name"] = "../escape.safetensors"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    elif tamper_kind == "bad_schema_version":
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["schema_version"] = True
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    reloaded = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert reloaded._compact_moe_info["loaded_from_int4_cache"] is False
    _assert_models_bit_identical(baseline, reloaded)
    assert torch.equal(_logits(baseline), _logits(reloaded))
    assert entry_dir.is_dir()
    assert [p for p in cache_root.iterdir() if p.name.startswith(".staging.")] == []


def test_same_size_payload_flip_rolls_back_dense_meta_placeholders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, seed=13)

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)
    load_compact_edama_model(str(model_dir), compute_device="cpu")

    entry_dir = _find_single_entry_dir(cache_root)
    expert_path = entry_dir / f"expert_L{MOE_LAYER}.safetensors"
    buf = bytearray(expert_path.read_bytes())
    buf[-8] ^= 0x01
    expert_path.write_bytes(bytes(buf))

    cfg = _tiny_cfg()
    with torch.device("meta"):
        meta_model = NemotronHForCausalLM(cfg)
    mod = Int4NemotronHExperts(cfg, group_size=64, storage_device="cpu", pin_memory=False)
    meta_model.model.layers[MOE_LAYER].mixer.experts = mod
    loaded_slots: dict[int, set[tuple[int, str]]] = {MOE_LAYER: set()}

    ok = int4_cache.try_load_int4_cache(
        meta_model,
        {MOE_LAYER: mod},
        loaded_slots,
        model_dir,
        _list_checkpoint_shards(model_dir),
        cfg,
        64,
        torch.device("cpu"),
        FP32_STRICT_SUFFIXES,
        _set_nested_tensor,
        cache_root=cache_root,
    )
    assert ok is False
    assert loaded_slots[MOE_LAYER] == set()
    non_expert_params = [p for n, p in meta_model.named_parameters() if ".mixer.experts." not in n]
    assert non_expert_params and all(p.is_meta for p in non_expert_params)


def test_mid_load_io_error_rolls_back_without_partial_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, seed=7)

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)
    load_compact_edama_model(str(model_dir), compute_device="cpu")

    cfg = _tiny_cfg()
    with torch.device("meta"):
        meta_model = NemotronHForCausalLM(cfg)
    mod = Int4NemotronHExperts(cfg, group_size=64, storage_device="cpu", pin_memory=False)
    meta_model.model.layers[MOE_LAYER].mixer.experts = mod
    experts_by_layer = {MOE_LAYER: mod}
    loaded_slots: dict[int, set[tuple[int, str]]] = {MOE_LAYER: set()}
    shards = _list_checkpoint_shards(model_dir)

    real_safe_open = int4_cache.safe_open
    calls = {"n": 0}

    def _flaky_safe_open(path: str, *args, **kwargs):
        calls["n"] += 1
        # Validation opens both shards (calls 1..2); load opens dense (call 3) then fails on expert (call 4).
        if calls["n"] == 4:
            raise OSError("simulated mid-load read failure")
        return real_safe_open(path, *args, **kwargs)

    monkeypatch.setattr(int4_cache, "safe_open", _flaky_safe_open)
    ok = int4_cache.try_load_int4_cache(
        meta_model,
        experts_by_layer,
        loaded_slots,
        model_dir,
        shards,
        cfg,
        64,
        torch.device("cpu"),
        FP32_STRICT_SUFFIXES,
        _set_nested_tensor,
        cache_root=cache_root,
    )
    assert ok is False
    assert loaded_slots[MOE_LAYER] == set()
    # Every non-expert parameter must still be on meta (zero partial dense mutation).
    non_expert_params = [p for n, p in meta_model.named_parameters() if ".mixer.experts." not in n]
    assert non_expert_params and all(p.is_meta for p in non_expert_params)


def test_atomic_save_failure_leaves_no_staging_and_respects_existing_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, seed=11)

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)

    # Simulate a write failure during save_file: no staging dirs or partial entry may remain.
    def _failing_save(*args, **kwargs):
        raise OSError("simulated short write")

    monkeypatch.setattr(int4_cache, "save_file", _failing_save)
    loaded = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert loaded._compact_moe_info["loaded_from_int4_cache"] is False
    assert list(cache_root.iterdir()) == []

    # Simulate insufficient disk space: save is skipped cleanly without breaking model load.
    monkeypatch.undo()
    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)
    monkeypatch.setattr(
        int4_cache.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=1024, used=1024, free=0),
    )
    loaded2 = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert loaded2._compact_moe_info["loaded_from_int4_cache"] is False
    assert list(cache_root.iterdir()) == []

    # If another process already owns entry_dir, try_save_int4_cache must not remove or alter its files.
    monkeypatch.undo()
    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)
    load_compact_edama_model(str(model_dir), compute_device="cpu")
    entry_dir = _find_single_entry_dir(cache_root)
    sentinel = entry_dir / "peer_marker.txt"
    sentinel.write_text("from-peer", encoding="utf-8")

    shards = _list_checkpoint_shards(model_dir)
    experts_by_layer = {MOE_LAYER: loaded2.model.layers[MOE_LAYER].mixer.experts}
    non_expert_keys = [n for n, _ in loaded2.named_parameters() if ".mixer.experts." not in n] + [
        n for n, _ in loaded2.named_buffers() if ".mixer.experts." not in n
    ]
    res = int4_cache.try_save_int4_cache(
        loaded2,
        experts_by_layer,
        non_expert_keys,
        model_dir,
        shards,
        loaded2.config,
        64,
        FP32_STRICT_SUFFIXES,
        cache_root=cache_root,
    )
    assert res == entry_dir
    assert sentinel.read_text(encoding="utf-8") == "from-peer"
    assert [p for p in cache_root.iterdir() if p.name.startswith(".staging.")] == []


def _pick_shard_with_middle_payload(model_dir: Path) -> tuple[Path, int]:
    min_payload = 2 * int4_cache._SHARD_SAMPLE_BYTES + 64
    for shard in sorted(model_dir.glob("*.safetensors")):
        raw = shard.read_bytes()
        header_size = struct.unpack("<Q", raw[:8])[0]
        data_start = 8 + header_size
        data_len = len(raw) - data_start
        if data_len >= min_payload:
            # Choose the sign byte of a BF16 element strictly outside head/tail sample windows.
            rel_even = ((data_len // 2) & ~1)
            mid_offset = data_start + rel_even + 1
            assert mid_offset >= data_start + int4_cache._SHARD_SAMPLE_BYTES
            assert mid_offset < len(raw) - int4_cache._SHARD_SAMPLE_BYTES
            return shard, mid_offset
    raise AssertionError("No source shard large enough for middle-byte mutation test")


@pytest.mark.parametrize("mode", ["in_place", "copy_replace"])
def test_source_shard_middle_byte_edit_with_restored_mtime_invalidates_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, seed=21)

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)

    first = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert first._compact_moe_info["loaded_from_int4_cache"] is False

    shard_path, mid_offset = _pick_shard_with_middle_payload(model_dir)
    orig_st = shard_path.stat()
    orig_bytes = shard_path.read_bytes()
    mutated_byte = orig_bytes[mid_offset] ^ 0x80

    if mode == "in_place":
        with shard_path.open("r+b") as fh:
            fh.seek(mid_offset)
            fh.write(bytes([mutated_byte]))
            fh.flush()
            os.fsync(fh.fileno())
        os.utime(shard_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    else:
        tmp_shard = model_dir / f"{shard_path.name}.tmp"
        buf = bytearray(orig_bytes)
        buf[mid_offset] = mutated_byte
        tmp_shard.write_bytes(bytes(buf))
        os.utime(tmp_shard, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
        os.replace(tmp_shard, shard_path)
        os.utime(shard_path, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

    after_st = shard_path.stat()
    assert after_st.st_size == orig_st.st_size
    assert after_st.st_mtime_ns == orig_st.st_mtime_ns

    reloaded = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert reloaded._compact_moe_info["loaded_from_int4_cache"] is False
    sa, sb = first.state_dict(), reloaded.state_dict()
    assert any(not torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


def test_missing_os_change_id_bypasses_cache_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "model"
    cache_root = tmp_path / "user_cache"
    _save_tiny_checkpoint(model_dir, seed=23)

    monkeypatch.setenv("EDAMA_INT4_CACHE", "1")
    monkeypatch.setattr(int4_cache, "default_cache_root", lambda: cache_root)
    monkeypatch.setattr(int4_cache, "_os_change_identity", lambda _fh, _st: None)

    loaded = load_compact_edama_model(str(model_dir), compute_device="cpu")
    assert loaded._compact_moe_info["loaded_from_int4_cache"] is False
    assert not cache_root.exists()
