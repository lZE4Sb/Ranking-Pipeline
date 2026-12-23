"""Тесты этапа 09a: кеш сырых логитов Cross-Encoder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.hybrid import _sha256_file
from src.rerank.model import (
    CE_MAX_LENGTH,
    CE_MODEL,
    CE_REVISION,
    ce_cache_descriptor,
    load_ce_cache,
    score_entries,
)


class FakeScorer:
    cache_identity = "test_fixture_v1"

    def __init__(self, fn=None):
        self.fn = fn or (lambda q, t: float(len(t)) + 0.01 * len(q))
        self.calls = 0
        self.environment = {"torch": "fake", "transformers": "fake"}
        self.tokenization = {
            "max_length": CE_MAX_LENGTH,
            "truncation": True,
            "padding": "per_batch",
            "precision": "fp32",
        }
        self.model_info = {"model": CE_MODEL, "revision": CE_REVISION}

    def score_pairs(self, pairs):
        self.calls += 1
        arr = np.asarray([self.fn(q, t) for q, t in pairs], dtype=np.float32)
        return arr, {
            "n_pairs": len(pairs),
            "n_batches": 1,
            "tokenization_sec": 0.0,
            "inference_sec": 0.0,
        }


class RaisingScorer:
    cache_identity = "test_fixture_v1"

    def score_pairs(self, pairs):
        raise AssertionError("model/scorer must not be used on cache hit")


def test_ce_cache_hit_miss_changed_texts_and_tamper(tmp_path):
    cache_dir = tmp_path / "cache"
    params = dict(
        model=CE_MODEL,
        revision=CE_REVISION,
        device="cpu",
        max_length=CE_MAX_LENGTH,
        batch_size=2,
        cache_dir=cache_dir,
        precision="fp32",
    )

    def _entries(query="q1", title="chair"):
        return [
            {
                "split": "train",
                "request_id": "r1",
                "item_id": "i1",
                "query_text": query,
                "title": title,
                "phase": "full_catalog",
            },
            {
                "split": "validation",
                "request_id": "v1",
                "item_id": "i1",
                "query_text": "q2",
                "title": "lamp",
                "phase": "judged_pool_extra",
            },
        ]

    entries = _entries()
    keys3 = {("train", "r1", "i1"), ("validation", "v1", "i1")}
    model = FakeScorer()
    logits1, info1, used = score_entries(entries, scorer=model, **params)
    assert info1["cache_hit"] is False
    assert used is model and model.calls == 2  # two phase/split groups
    assert info1["descriptor"]["tokenization"]["padding"] == "per_batch"
    assert info1["descriptor"]["compute"]["eval"] is True
    assert info1["descriptor"]["compute"]["inference_mode"] is True
    assert set(logits1) == keys3
    assert info1["cache_parquet_sha256"]
    assert info1["cache_payload_sha256"]
    assert info1["n_pairs"] == 2

    # second call uses cache and must not touch model or a raising scorer
    logits2, info2, used2 = score_entries(entries, scorer=RaisingScorer(), **params)
    assert info2["cache_hit"] is True
    assert used2 is None
    assert logits2 == logits1
    assert info2["timings"]["model_loaded"] is False
    assert info2["timings"]["model_load_sec"] == 0.0

    # changed title/query yields a different key/cache miss
    changed_entries = _entries(title="chair!")
    changed_logits, info3, _ = score_entries(
        changed_entries, scorer=FakeScorer(), **params
    )
    assert info3["cache_hit"] is False
    assert info3["cache_key"] != info1["cache_key"]
    assert set(changed_logits) == keys3

    # key depends on model/revision/tokenization/compute settings and both texts
    base_key, base_desc, canonical, _ = ce_cache_descriptor(
        entries,
        model=CE_MODEL,
        revision=CE_REVISION,
        max_length=CE_MAX_LENGTH,
        batch_size=2,
        device="cpu",
    )
    _, cache_desc, _, _ = ce_cache_descriptor(
        entries, model=CE_MODEL, revision=CE_REVISION, max_length=CE_MAX_LENGTH,
        batch_size=2, device="cpu", backend={"kind": "injected", "identity": model.cache_identity},
    )
    keys = {base_key}
    for change in (
        dict(model="other"),
        dict(revision="other"),
        dict(max_length=64),
        dict(batch_size=4),
        dict(device="cuda"),
        dict(precision="fp16"),
    ):
        kwargs = dict(
            model=CE_MODEL,
            revision=CE_REVISION,
            max_length=CE_MAX_LENGTH,
            batch_size=2,
            device="cpu",
            precision="fp32",
        )
        kwargs.update(change)
        keys.add(ce_cache_descriptor(entries, **kwargs)[0])
    keys.add(
        ce_cache_descriptor(
            changed_entries,
            model=CE_MODEL,
            revision=CE_REVISION,
            max_length=CE_MAX_LENGTH,
            batch_size=2,
            device="cpu",
        )[0]
    )
    assert len(keys) == 8

    # tampered parquet bytes are rejected even if IDs/dimension stay valid
    cache_path = Path(info1["cache_path"])
    frame = pl.read_parquet(cache_path).sort(["split", "request_id", "item_id"]).with_columns(
        pl.col("logit").reverse()
    )
    frame.write_parquet(cache_path)
    with pytest.raises(ValueError, match="cache checksum mismatch"):
        score_entries(entries, scorer=FakeScorer(), **params)
    # if parquet sha in meta is also updated, payload hash still catches it
    meta_path = cache_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["parquet_sha256"] = _sha256_file(cache_path)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="payload checksum mismatch"):
        load_ce_cache(cache_dir, info1["cache_key"], cache_desc, canonical)


def test_injected_scores_cannot_supply_real_model_cache(tmp_path, monkeypatch):
    cfg = dict(model=CE_MODEL, revision=CE_REVISION, device="cpu",
               max_length=128, batch_size=2, cache_dir=tmp_path)
    entries = [dict(split="train", request_id="q", item_id="i", query_text="chair",
                    title="blue chair", phase="full_catalog")]
    score_entries(entries, scorer=FakeScorer(), **cfg)

    def never_load(**kwargs):
        raise RuntimeError("cold real model")

    monkeypatch.setattr("src.rerank.model.load_cross_encoder", never_load)
    with pytest.raises(RuntimeError, match="cold real model"):
        score_entries(entries, **cfg)


def test_local_tokenizer_affects_cache_identity(tmp_path, monkeypatch):
    from src.rerank import model

    path = tmp_path / "model.safetensors"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(model, "CE_WEIGHTS_SHA256", _sha256_file(path))
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("first", encoding="utf-8")
    first = model._backend_identity(None, str(tmp_path))
    tokenizer.write_text("second", encoding="utf-8")
    assert model._backend_identity(None, str(tmp_path)) != first
    path.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="weights"):
        model._backend_identity(None, str(tmp_path))


def test_cuda_timing_waits_for_forward():
    from types import SimpleNamespace
    from src.rerank.model import FrozenCrossEncoder
    from contextlib import nullcontext

    events = []
    torch = SimpleNamespace(
        cuda=SimpleNamespace(synchronize=lambda: events.append("sync")),
        inference_mode=nullcontext,
    )
    class Logits:
        shape = (1, 1)
        def __getitem__(self, _):
            events.append("read")
            return SimpleNamespace(detach=lambda: self)
        def cpu(self):
            return SimpleNamespace(numpy=lambda: np.array([3.0]))

    def forward(**kwargs):
        events.append("forward")
        return SimpleNamespace(logits=Logits())

    encoder = FrozenCrossEncoder(
        tokenizer=lambda *a, **k: {}, model=forward, torch=torch, device="cuda",
        max_length=128, batch_size=2, model_name=CE_MODEL, revision=CE_REVISION,
        local_model=None, tokenization={}, environment={}, model_info={},
    )
    encoder.score_pairs([("q", "title")])
    i = events.index("forward")
    assert events[i - 1:i + 3] == ["sync", "forward", "sync", "read"]
