"""Keyword index and hybrid search: real FAISS, deterministic fake embeddings."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi import HTTPException

from app.api import dependencies
from app.api.dependencies import _load_retriever, get_retriever_factory
from app.api.routes_tasks import RecordingSearcher
from app.core.config import Settings
from app.rag.embeddings import EmbeddingSpec
from app.rag.index import FaissStore, IndexRebuildRequired
from app.rag.keyword_index import KeywordIndex, tokenize
from app.rag.retriever import Retriever

SPEC = EmbeddingSpec("fixture", "revision-1", 2, 256)


class AngleEmbedder:
    """Texts ending in "@<degrees>" point that way, so a test chooses every cosine.
    A text without an angle, such as a query, points at 0 degrees."""

    spec = SPEC

    def encode(self, texts: list[str]) -> Any:
        angles = [np.radians(float(t.rsplit("@", 1)[1]) if "@" in t else 0.0) for t in texts]
        return np.array([[np.cos(a), np.sin(a)] for a in angles], dtype=np.float32).reshape(-1, 2)


def build(texts: dict[str, str], mode: Any = "hybrid", **kwargs: Any) -> Retriever:
    chunks: list[dict[str, str | int]] = [
        {
            "chunk_id": name,
            "document_id": name,
            "source": f"/{name}.md",
            "content_sha256": "revision",
            "chunk_index": 0,
            "text": text,
        }
        for name, text in texts.items()
    ]
    built = Retriever.build(chunks, AngleEmbedder())
    return Retriever(built.store, AngleEmbedder(), mode=mode, **kwargs)


def filler(n: int) -> dict[str, str]:
    """n passages at 1, 2, 3... degrees: close to every query, and sharing no words with it."""
    return {f"f{i:02}": f"filler passage @{i + 1}" for i in range(n)}


# --- tokens and BM25 -----------------------------------------------------------


@pytest.mark.parametrize(
    "text,tokens",
    [
        ("(CHK-4471),", ["chk-4471", "chk", "4471"]),
        ("1200-AR 2026-11", ["1200-ar", "1200", "ar", "2026-11", "2026", "11"]),
        ("$25,000. 25000", ["25000", "25000"]),
        ("$1,250,000/month", ["1250000/month", "1250000", "month"]),
        ("3.5% **Stale**", ["3.5", "stale"]),
        ("-- ?! |", []),
        ("", []),
    ],
)
def test_tokenize(text: str, tokens: list[str]) -> None:
    assert tokenize(text) == tokens


def test_keyword_search_ranks_rare_words_and_omits_passages_without_a_match() -> None:
    index = KeywordIndex(["the policy", "the C-CASH-03 policy", "the policy the", "unrelated"])
    assert index.search("the c-cash-03 policy", 10, ["a", "b", "c", "d"])[0] == 1
    assert 3 not in index.search("the c-cash-03 policy", 10, ["a", "b", "c", "d"])
    assert index.search("missing", 10, ["a", "b", "c", "d"]) == []


def test_keyword_ties_follow_chunk_id_and_repeated_query_words_count_once() -> None:
    index = KeywordIndex(["stale check", "stale check", "check"])
    ids = ["b", "a", "c"]
    assert index.search("stale", 10, ids) == [1, 0]
    assert index.search("stale stale stale check", 10, ids) == index.search("stale check", 10, ids)


def test_a_word_in_every_passage_still_matches() -> None:
    assert KeywordIndex(["cash", "cash"]).search("cash", 5, ["a", "b"]) == [0, 1]


# --- fusion --------------------------------------------------------------------


def test_keyword_only_match_has_a_real_cosine_and_reaches_the_top_five() -> None:
    retriever = build({**filler(30), "code": "control C-CASH-03 @60"})
    hits = retriever.search("C-CASH-03", top_k=5)
    hit = next(h for h in hits if h["chunk_id"] == "code")
    assert hit["score"] == pytest.approx(0.5, abs=1e-5)  # cos 60 degrees
    assert (hit["vector_rank"], hit["keyword_rank"]) == (None, 1)
    assert hit["fused_score"] == pytest.approx(1 / 61)


def test_vector_only_match_keeps_its_rank_and_fused_order_is_not_cosine_order() -> None:
    hits = build({"near": "nothing @1", "both": "stale @5"}).search("stale")
    assert [h["chunk_id"] for h in hits] == ["both", "near"]
    assert hits[0]["score"] < hits[1]["score"]
    assert (hits[1]["vector_rank"], hits[1]["keyword_rank"]) == (1, None)
    assert hits[0]["fused_score"] == pytest.approx(1 / 62 + 1 / 61)


def test_fused_ties_follow_chunk_id() -> None:
    # "b" is first by vector only, "a" first by keyword only.
    texts = {"b": "nothing @0", **{f"z{i:02}": f"filler @{i + 1}" for i in range(20)}}
    hits = build({**texts, "a": "stale @80"}).search("stale", top_k=2)
    assert [h["chunk_id"] for h in hits] == ["a", "b"]
    assert hits[0]["fused_score"] == hits[1]["fused_score"]


@pytest.mark.parametrize("query", ["absent", "?!"])
def test_without_keyword_matches_hybrid_returns_the_vector_results(query: str) -> None:
    texts = filler(30)
    vector = build(texts, "vector").search(query)
    hybrid = build(texts).search(query)
    assert [(h["chunk_id"], h["score"]) for h in hybrid] == [
        (h["chunk_id"], h["score"]) for h in vector
    ]
    assert all(h["keyword_rank"] is None for h in hybrid)


def test_vector_mode_hits_are_unchanged() -> None:
    hits = build({"a": "stale @10", "b": "other @20"}, "vector").search("stale")
    assert [h["chunk_id"] for h in hits] == ["a", "b"]
    assert "fused_score" not in hits[0] and "keyword_rank" not in hits[0]


@pytest.mark.parametrize("size,top_k,expected", [(3, 5, 3), (3, 1, 1), (40, 25, 25), (0, 5, 0)])
def test_corpus_and_top_k_sizes(size: int, top_k: int, expected: int) -> None:
    hits = build(filler(size)).search("filler", top_k=top_k)
    assert len(hits) == expected == len({h["chunk_id"] for h in hits})


def test_reranker_sees_every_fused_candidate_before_the_cut() -> None:
    class PreferCode:
        def score(self, query: str, texts: list[str]) -> list[float]:
            assert len(texts) == 21  # 20 by vector, plus one found only by keyword
            return [float("C-CASH-03" in text) for text in texts]

    retriever = build({**filler(30), "code": "C-CASH-03 @60"}, reranker=PreferCode())
    [hit] = retriever.search("C-CASH-03", top_k=1)
    assert (hit["chunk_id"], hit["rerank_score"]) == ("code", 1.0)


def test_min_score_is_rejected_in_hybrid_mode() -> None:
    with pytest.raises(ValueError, match="min_score is not supported in hybrid"):
        build(filler(3)).search("filler", min_score=0.1)


def test_search_text_is_what_keyword_search_indexes() -> None:
    chunk: dict[str, str | int] = {
        "chunk_id": "a",
        "document_id": "a",
        "source": "/a.md",
        "content_sha256": "r",
        "chunk_index": 1,
        "text": "[Heading]\nbody",
        "search_text": "body",
    }
    retriever = Retriever.build([chunk], AngleEmbedder(), mode="hybrid")
    assert retriever.search("heading")[0]["keyword_rank"] is None
    assert retriever.search("body")[0]["text"] == "[Heading]\nbody"


# --- snapshots -----------------------------------------------------------------


def save(directory: Path) -> tuple[Path, Path]:
    manifest = build({**filler(5), "code": "C-CASH-03 @60"}).store.save(directory)
    return manifest, manifest.with_name(manifest.name.replace("manifest", "keyword"))


def edit(manifest: Path, **changes: Any) -> None:
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), **changes}))


def test_snapshot_roundtrip_gives_the_same_hybrid_results(tmp_path: Path) -> None:
    built = build({**filler(5), "code": "C-CASH-03 @60"})
    built.store.save(tmp_path)
    loaded = Retriever(FaissStore.load(tmp_path, SPEC), AngleEmbedder(), mode="hybrid")
    assert loaded.search("C-CASH-03") == built.search("C-CASH-03")


@pytest.mark.parametrize("damage", ["corrupt", "missing", "settings", "version 1"])
def test_unusable_keyword_data_fails_hybrid_and_leaves_vector_working(
    tmp_path: Path, damage: str
) -> None:
    manifest, keyword = save(tmp_path)
    if damage == "corrupt":
        keyword.write_bytes(b"{}")
    elif damage == "missing":
        keyword.unlink()
    elif damage == "settings":
        edit(manifest, keyword={"tokenizer": "older", "k1": 1.5, "b": 0.75})
    else:
        edit(manifest, schema_version=1)
    store = FaissStore.load(tmp_path, SPEC)
    assert len(Retriever(store, AngleEmbedder()).search("x")) == 5
    with pytest.raises(IndexRebuildRequired, match="rebuild the index"):
        Retriever(store, AngleEmbedder(), mode="hybrid")


def test_both_modes_in_one_process_share_one_index(tmp_path: Path) -> None:
    save(tmp_path)
    embedder, generation = AngleEmbedder(), (tmp_path / "CURRENT").read_text()
    vector = _load_retriever(str(tmp_path), generation, embedder, "vector")
    hybrid = _load_retriever(str(tmp_path), generation, embedder, "hybrid")
    assert "code" not in [h["chunk_id"] for h in vector.search("C-CASH-03", 5)]
    assert "code" in [h["chunk_id"] for h in hybrid.search("C-CASH-03", 5)]
    assert vector.store is hybrid.store  # type: ignore[attr-defined]


def test_the_api_says_to_rebuild_an_old_index(tmp_path: Path) -> None:
    (tmp_path / "demo" / "docs").mkdir(parents=True)
    manifest, _ = save(tmp_path / "demo" / "index")
    edit(manifest, schema_version=1)
    settings = Settings(
        corpora_dir=str(tmp_path), retrieval_mode="hybrid", rerank=False, _env_file=None
    )
    with pytest.raises(HTTPException) as caught:
        get_retriever_factory(settings, AngleEmbedder())("demo")
    assert caught.value.status_code == 503
    assert "rebuild the index" in caught.value.detail
    vector = settings.model_copy(update={"retrieval_mode": "vector"})
    assert get_retriever_factory(vector, AngleEmbedder())("demo").search("x", 1)


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_the_rerank_setting_applies_to_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    (tmp_path / "demo" / "docs").mkdir(parents=True)
    save(tmp_path / "demo" / "index")

    class PreferCode:
        def score(self, query: str, texts: list[str]) -> list[float]:
            return [float("C-CASH-03" in text) for text in texts]

    monkeypatch.setattr(dependencies, "_reranker", lambda local_files_only: PreferCode())
    on = Settings(corpora_dir=str(tmp_path), retrieval_mode=mode, _env_file=None)  # type: ignore[arg-type]
    off = on.model_copy(update={"rerank": False})
    assert "rerank_score" in get_retriever_factory(on, AngleEmbedder())("demo").search("x", 1)[0]
    assert (
        "rerank_score" not in get_retriever_factory(off, AngleEmbedder())("demo").search("x", 1)[0]
    )


@pytest.mark.parametrize("reranker", [None, object()])
def test_a_live_task_trace_names_the_mode_and_reranker_used(reranker: Any) -> None:
    """Traces read both from the searcher the API wraps around the retriever."""
    live = RecordingSearcher(build(filler(1), reranker=reranker))
    assert (live.mode, live.reranker) == ("hybrid", reranker)


def test_hybrid_with_the_reranker_is_the_default() -> None:
    fields = Settings.model_fields
    assert (fields["retrieval_mode"].default, fields["rerank"].default) == ("hybrid", True)
