"""Тесты этапа 08a: точный dense-поиск FAISS и кеш BGE-эмбеддингов."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from src.data.contracts import ITEM_ID, REQUEST_ID
from src.retrieval.dense import build_index, read_vector_parquet, retrieve
from src.retrieval.embeddings import (
    BGE_MODEL,
    BGE_QUERY_PREFIX,
    BGE_REVISION,
    add_query_prefix,
    compute_cache_key,
    get_or_encode_vectors,
    load_cached_vectors,
)


def _write_vectors(path, id_column, ids, vectors):
    frame = pl.DataFrame(
        {
            id_column: list(ids),
            "vector": [list(map(float, row)) for row in vectors],
        }
    )
    frame.write_parquet(path)
    return path


# --- dense retrieval -------------------------------------------------------


def test_dense_matches_numpy_handles_ties_and_permutation(tmp_path):
    catalog = pl.DataFrame(
        {ITEM_ID: ["a", "b", "c", "d", "e"], "title": ["a", "b", "c", "d", "e"]}
    )
    item_vectors = pl.DataFrame(
        {
            ITEM_ID: ["a", "b", "c", "d", "e"],
            "vector": [
                [1.0, 0.0],
                [0.5, 0.5],
                [0.5, 0.5],
                [0.5, 0.5],
                [-1.0, 0.0],
            ],
        }
    )
    query_vectors = pl.DataFrame(
        {REQUEST_ID: ["q1"], "vector": [[1.0, 0.0]]}
    )
    requests = pl.DataFrame({REQUEST_ID: ["q1"], "query_text": ["q1"]})
    index = build_index(item_vectors, catalog, dim=2)
    candidates = retrieve(index, query_vectors, requests, k=2)
    # tie group b,c,d at boundary: deterministic by item_id -> a,b
    assert candidates.select([REQUEST_ID, ITEM_ID]).to_dicts() == [
        {REQUEST_ID: "q1", ITEM_ID: "a"},
        {REQUEST_ID: "q1", ITEM_ID: "b"},
    ]
    assert candidates["source_rank"].to_list() == [1, 2]
    assert candidates["source"].to_list() == ["dense", "dense"]
    # compare with numpy cosine on all items for full top catalog
    full = retrieve(index, query_vectors, requests, k=10)
    mat = np.asarray(item_vectors["vector"].to_list(), dtype=np.float64)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    q = np.array(query_vectors["vector"][0], dtype=np.float64)
    q /= np.linalg.norm(q)
    raw_scores = mat @ q
    order = sorted(
        range(len(mat)), key=lambda pos: (-raw_scores[pos], item_vectors[ITEM_ID][pos])
    )
    expected_ids = [item_vectors[ITEM_ID][pos] for pos in order]
    assert full[ITEM_ID].to_list() == expected_ids
    assert full["source_rank"].to_list() == list(range(1, 6))
    assert np.allclose(full["source_score"].to_numpy(), raw_scores[order])

    # permutation of catalog/vector rows must not change output
    perm = [3, 0, 4, 1, 2]
    shuffled_catalog = catalog[perm]
    shuffled_vectors = item_vectors[perm]
    idx2 = build_index(shuffled_vectors, shuffled_catalog, dim=2)
    assert retrieve(idx2, query_vectors, requests, k=10).equals(full)


def test_dense_allows_negative_scores_and_validation_errors(tmp_path):
    catalog = pl.DataFrame({ITEM_ID: ["a", "b"], "title": ["a", "b"]})
    vectors = pl.DataFrame(
        {ITEM_ID: ["a", "b"], "vector": [[-1.0, 0.0], [0.0, 1.0]]}
    )
    queries = pl.DataFrame({REQUEST_ID: ["q"], "vector": [[1.0, 0.0]]})
    requests = pl.DataFrame({REQUEST_ID: ["q"], "query_text": ["q"]})
    index = build_index(vectors, catalog, dim=2)
    result = retrieve(index, queries, requests, k=2)
    assert result[ITEM_ID].to_list() == ["b", "a"]
    assert result["source_score"].to_list()[0] == pytest.approx(0.0, abs=1e-6)
    assert result["source_score"].to_list()[1] == pytest.approx(-1.0, abs=1e-6)

    # zero norm
    zero_path = _write_vectors(
        tmp_path / "zero.parquet", ITEM_ID, ["a", "b"], [[0, 0], [1, 0]]
    )
    with pytest.raises(ValueError, match="positive finite norms"):
        read_vector_parquet(
            zero_path, id_column=ITEM_ID, expected_ids=["a", "b"], dim=2
        )
    # float64 finite but float32 overflow
    huge_path = _write_vectors(
        tmp_path / "huge.parquet", ITEM_ID, ["a"], [[1e39, 0.0]]
    )
    with pytest.raises(ValueError, match="non-finite"):
        read_vector_parquet(huge_path, id_column=ITEM_ID, expected_ids=["a"])
    # missing/extra IDs and dimension mismatch
    missing_path = _write_vectors(
        tmp_path / "missing.parquet", ITEM_ID, ["a"], [[1.0, 0.0]]
    )
    with pytest.raises(ValueError, match="ID set mismatch"):
        read_vector_parquet(missing_path, id_column=ITEM_ID, expected_ids=["a", "b"])
    extra_path = _write_vectors(
        tmp_path / "extra.parquet",
        ITEM_ID,
        ["a", "b", "c"],
        [[1, 0], [0, 1], [1, 1]],
    )
    with pytest.raises(ValueError, match="ID set mismatch"):
        read_vector_parquet(extra_path, id_column=ITEM_ID, expected_ids=["a", "b"])
    dim_path = _write_vectors(
        tmp_path / "dim.parquet", ITEM_ID, ["a"], [[1.0, 0.0, 0.0]]
    )
    with pytest.raises(ValueError, match="dimension"):
        read_vector_parquet(dim_path, id_column=ITEM_ID, expected_ids=["a"], dim=2)
    # duplicate ids
    dup = pl.DataFrame(
        {ITEM_ID: ["a", "a"], "vector": [[1.0, 0.0], [0.0, 1.0]]}
    )
    with pytest.raises(ValueError, match="unique"):
        build_index(dup, catalog, dim=2)
    with pytest.raises(ValueError, match="unique"):
        read_vector_parquet(
            _write_vectors(
                tmp_path / "dup.parquet", ITEM_ID, ["a", "a"], [[1, 0], [0, 1]]
            ),
            id_column=ITEM_ID,
            expected_ids=["a"],
        )
    # query id mismatch / missing query vector
    with pytest.raises(ValueError, match="ID set mismatch"):
        retrieve(
            index,
            pl.DataFrame({REQUEST_ID: ["other"], "vector": [[1.0, 0.0]]}),
            requests,
            k=2,
        )


def test_dense_k_larger_than_catalog():
    catalog = pl.DataFrame({ITEM_ID: ["a", "b"], "title": ["a", "b"]})
    vectors = pl.DataFrame(
        {ITEM_ID: ["a", "b"], "vector": [[1.0, 0.0], [0.0, 1.0]]}
    )
    queries = pl.DataFrame({REQUEST_ID: ["q"], "vector": [[1.0, 0.0]]})
    requests = pl.DataFrame({REQUEST_ID: ["q"], "query_text": ["q"]})
    index = build_index(vectors, catalog, dim=2)
    result = retrieve(index, queries, requests, k=100)
    assert result.height == 2


# --- embeddings cache ------------------------------------------------------


def _embedding_params(tmp_path: Path, **overrides):
    params = {
        "model": BGE_MODEL,
        "revision": BGE_REVISION,
        "dim": 2,
        "query_prefix": BGE_QUERY_PREFIX,
        "batch_size": 2,
        "max_length": 8,
        "precision": "fp32",
        "device": "cpu",
        "cache_dir": str(tmp_path / "cache"),
        "model_cache_dir": str(tmp_path / "models"),
    }
    params.update(overrides)
    return params


def test_embeddings_prefix_cache_and_changed_texts(tmp_path):
    seen: list[list[str]] = []

    def fake_encoder(texts):
        seen.append(list(texts))
        return np.asarray(
            [[1.0 + (len(t) % 7), float(len(t))] for t in texts], dtype=np.float32
        )

    params = _embedding_params(tmp_path)
    cache_dir = tmp_path / "cache"
    items, item_meta = get_or_encode_vectors(
        role="items",
        ids=["i2", "i1"],
        texts=["beta title", "alpha title"],
        id_column=ITEM_ID,
        params=params,
        cache_dir=cache_dir,
        encoder=fake_encoder,
    )
    assert item_meta["cache_hit"] is False
    assert seen[-1] == ["alpha title", "beta title"]  # no prefix for items
    assert items[ITEM_ID].to_list() == ["i1", "i2"]
    assert item_meta["encode_sec"] >= 0.0

    # repeated call uses cache and does not call encoder
    calls_before = len(seen)
    items2, item_meta2 = get_or_encode_vectors(
        role="items",
        ids=["i2", "i1"],
        texts=["beta title", "alpha title"],
        id_column=ITEM_ID,
        params=params,
        cache_dir=cache_dir,
        encoder=fake_encoder,
    )
    assert item_meta2["cache_hit"] is True
    assert len(seen) == calls_before
    assert items2.equals(items)

    # query prefix added exactly once, including text already carrying prefix
    queries, q_meta = get_or_encode_vectors(
        role="queries",
        ids=["q1", "q2"],
        texts=["hello", add_query_prefix("already", BGE_QUERY_PREFIX)],
        id_column=REQUEST_ID,
        params=params,
        cache_dir=cache_dir,
        encoder=fake_encoder,
    )
    assert seen[-1][0] == BGE_QUERY_PREFIX + "hello"
    assert seen[-1][1] == BGE_QUERY_PREFIX + "already"
    assert q_meta["cache_hit"] is False
    assert q_meta["tokenization"]["query_prefix"] == BGE_QUERY_PREFIX
    assert queries[REQUEST_ID].to_list() == ["q1", "q2"]
    # saved metadata records item/query tokenization and params
    meta_files = list(cache_dir.glob("items_*.json"))
    assert len(meta_files) == 1
    saved = json.loads(meta_files[0].read_text(encoding="utf-8"))
    assert saved["tokenization"]["precision"] == "fp32"
    assert saved["params"]["model"] == BGE_MODEL

    # changed texts miss old cache and yield a new key/texts hash
    key_before, sha_before = compute_cache_key(
        "items", ["i1", "i2"], ["alpha title", "beta title"], params
    )
    key_after, sha_after = compute_cache_key(
        "items", ["i1", "i2"], ["alpha title!", "beta title"], params
    )
    assert key_before != key_after and sha_before != sha_after
    _, changed_meta = get_or_encode_vectors(
        role="items",
        ids=["i1", "i2"],
        texts=["alpha title!", "beta title"],
        id_column=ITEM_ID,
        params=params,
        cache_dir=cache_dir,
        encoder=fake_encoder,
    )
    assert changed_meta["cache_hit"] is False
    assert changed_meta["cache_key"] != item_meta["cache_key"]
    # tampered texts hash in cache metadata is rejected
    cached = load_cached_vectors(
        cache_dir,
        "items",
        item_meta["cache_key"],
        expected_ids=["i1", "i2"],
        id_column=ITEM_ID,
        dim=2,
        texts_sha256="deadbeef",
    )
    assert cached is None

    # cache key separated by model/revision/params/role
    key_model, _ = compute_cache_key(
        "items",
        ["i1", "i2"],
        ["alpha title", "beta title"],
        {**params, "model": "other"},
    )
    key_rev, _ = compute_cache_key(
        "items",
        ["i1", "i2"],
        ["alpha title", "beta title"],
        {**params, "revision": "other"},
    )
    key_batch, _ = compute_cache_key(
        "items",
        ["i1", "i2"],
        ["alpha title", "beta title"],
        {**params, "batch_size": 4},
    )
    key_role, _ = compute_cache_key(
        "queries", ["i1", "i2"], ["alpha title", "beta title"], params
    )
    assert len({key_before, key_model, key_rev, key_batch, key_role}) == 5
    # only fp32 allowed and empty prefix not duplicated
    with pytest.raises(ValueError, match="fp32"):
        get_or_encode_vectors(
            role="items",
            ids=["i1"],
            texts=["alpha"],
            id_column=ITEM_ID,
            params={**params, "precision": "fp16"},
            cache_dir=cache_dir,
            encoder=fake_encoder,
        )


def test_cache_refuses_valid_vectors_reassigned_to_other_items(tmp_path):
    kwargs = dict(
        role="items", ids=["a", "b"], texts=["chair", "lamp"],
        id_column=ITEM_ID, params=_embedding_params(tmp_path), cache_dir=tmp_path,
        encoder=lambda texts: np.eye(2, dtype=np.float32),
    )
    frame, info = get_or_encode_vectors(**kwargs)
    frame.with_columns(pl.col("vector").reverse()).write_parquet(info["cache_path"])
    with pytest.raises(ValueError, match="cache checksum"):
        get_or_encode_vectors(**kwargs)
