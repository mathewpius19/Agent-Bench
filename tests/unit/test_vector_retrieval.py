"""Offline regression coverage: real FAISS, deterministic fake embeddings."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from app.rag.embeddings import EmbeddingSpec, SentenceTransformerEmbedder, normalized_vectors
from app.rag.index import FaissStore
from app.rag.retriever import Retriever

SPEC = EmbeddingSpec("fixture", "revision-1", 3, 256)


def record(name, text):
    return {
        "chunk_id": name,
        "document_id": name,
        "source": f"/{name}.md",
        "content_sha256": "revision",
        "chunk_index": 0,
        "text": text,
    }


class FakeEmbedder:
    spec = SPEC

    def encode(self, texts):
        values = {"retry": [1, 0, 0], "payments": [0, 1, 0], "other": [0, 0, 1]}
        return np.array([values[text] for text in texts], dtype=np.float32).reshape(-1, 3)


@pytest.fixture
def retriever():
    return Retriever.build([record("a", "retry"), record("b", "payments")], FakeEmbedder())


def test_exact_cosine_and_provenance(retriever):
    hits = retriever.search("retry", top_k=10)
    assert [hit["chunk_id"] for hit in hits] == ["a", "b"]
    assert [hit["score"] for hit in hits] == pytest.approx([1, 0])
    assert hits[0]["source"] == "/a.md"
    assert hits[0]["text"] == "retry"


def test_threshold_does_not_force_evidence(retriever):
    assert retriever.search("other", min_score=0.1) == []


def test_empty_index_never_embeds_query():
    retriever = Retriever.build([], FakeEmbedder())
    assert retriever.search("not-in-fake-vocabulary") == []


def test_model_mismatch(retriever):
    wrong = FakeEmbedder()
    wrong.spec = replace(SPEC, revision="revision-2")
    with pytest.raises(ValueError, match="match"):
        Retriever(retriever.store, wrong)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, 1001])
def test_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.search("retry", top_k=top_k)


@pytest.mark.parametrize("threshold", [-2, 2, float("nan"), float("inf")])
def test_invalid_threshold(retriever, threshold):
    with pytest.raises(ValueError):
        retriever.search("retry", min_score=threshold)


@pytest.mark.parametrize("query", ["", "  "])
def test_blank_query(retriever, query):
    with pytest.raises(ValueError):
        retriever.search(query)


def test_duplicate_chunk_ids():
    with pytest.raises(ValueError, match="unique"):
        Retriever.build([record("a", "retry"), record("a", "payments")], FakeEmbedder())


@pytest.mark.parametrize(
    "vectors", [[[0, 0, 0]], [[float("nan"), 0, 1]], [[1, 0]], [[float("inf"), 0, 1]]]
)
def test_invalid_vectors(vectors):
    with pytest.raises(ValueError):
        FaissStore([record("a", "retry")], vectors, SPEC)


def test_vectors_normalized_without_mutating_input():
    vectors = np.array([[3, 4, 0]], dtype=np.float32)
    result = normalized_vectors(vectors, 1, 3)
    np.testing.assert_allclose(result, [[0.6, 0.8, 0]])
    np.testing.assert_array_equal(vectors, [[3, 4, 0]])
    assert result.dtype == np.float32 and result.flags.c_contiguous


def test_input_and_search_results_do_not_mutate_store():
    chunks = [record("a", "retry")]
    store = FaissStore(chunks, [[1, 0, 0]], SPEC)
    chunks[0]["text"] = "mutated"
    hit = store.search([[1, 0, 0]])[0]
    assert hit["text"] == "retry"
    hit["text"] = "changed result"
    assert store.search([[1, 0, 0]])[0]["text"] == "retry"


def test_save_load_roundtrip(retriever, tmp_path):
    retriever.store.save(tmp_path)
    loaded = Retriever(FaissStore.load(tmp_path, SPEC), FakeEmbedder())
    assert loaded.search("retry") == retriever.search("retry")


def test_empty_roundtrip(tmp_path):
    store = FaissStore([], np.empty((0, 3)), SPEC)
    store.save(tmp_path)
    assert FaissStore.load(tmp_path, SPEC).count == 0


@pytest.mark.parametrize("suffix", ["faiss", "chunks.json"])
def test_corrupt_artifact_rejected_before_deserialization(retriever, tmp_path, suffix):
    retriever.store.save(tmp_path)
    generation = (tmp_path / "CURRENT").read_text()
    (tmp_path / f"{generation}.{suffix}").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        FaissStore.load(tmp_path, SPEC)


def test_manifest_model_mismatch(retriever, tmp_path):
    retriever.store.save(tmp_path)
    with pytest.raises(ValueError, match="configuration mismatch"):
        FaissStore.load(tmp_path, replace(SPEC, model="other"))


def test_manifest_count_mismatch(retriever, tmp_path):
    manifest = retriever.store.save(tmp_path)
    data = json.loads(manifest.read_text())
    data["count"] = 999
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="count"):
        FaissStore.load(tmp_path, SPEC)


def test_failed_publication_preserves_previous_snapshot(retriever, tmp_path, monkeypatch):
    retriever.store.save(tmp_path)
    previous = (tmp_path / "CURRENT").read_text()

    def fail(*args):
        raise OSError("simulated failure")

    monkeypatch.setattr("app.rag.index.os.replace", fail)
    with pytest.raises(OSError):
        retriever.store.save(tmp_path)
    assert (tmp_path / "CURRENT").read_text() == previous
    assert FaissStore.load(tmp_path, SPEC).count == 2


def test_full_rebuild_replaces_old_documents(retriever, tmp_path):
    retriever.store.save(tmp_path)
    replacement = Retriever.build([record("c", "other")], FakeEmbedder())
    replacement.store.save(tmp_path)
    loaded = Retriever(FaissStore.load(tmp_path, SPEC), FakeEmbedder())
    assert [hit["chunk_id"] for hit in loaded.search("other")] == ["c"]


def test_optional_reranking_preserves_cosine_and_provenance(retriever):
    class Reverse:
        def score(self, query, texts):
            return [0.1, 0.9]

    reranked = Retriever(retriever.store, FakeEmbedder(), Reverse())
    hit = reranked.search("retry", top_k=1, candidate_k=2)[0]
    assert hit["chunk_id"] == "b"
    assert hit["score"] == 0
    assert hit["rerank_score"] == 0.9
    assert hit["text"] == "payments"


def test_a_reranker_sees_more_candidates_than_are_returned():
    seen = []

    class Last:
        def score(self, query, texts):
            seen.append(len(texts))
            return [float(text == "passage 14") for text in texts]

    class Ranked(FakeEmbedder):
        def encode(self, texts):
            ranks = [int(t.split()[1]) if t.startswith("passage") else 0 for t in texts]
            return np.array([[np.cos(r / 30), np.sin(r / 30), 0] for r in ranks], dtype=np.float32)

    built = Retriever.build([record(f"{i:02}", f"passage {i}") for i in range(30)], Ranked())
    hits = Retriever(built.store, built.embedder, Last()).search("q", top_k=2)
    assert seen == [20]
    assert [hit["text"] for hit in hits] == ["passage 14", "passage 0"]
    assert [hit["text"] for hit in built.search("q", top_k=2)] == ["passage 0", "passage 1"]


@pytest.mark.parametrize("scores", [[1], [1, float("nan")]])
def test_invalid_reranker_output(retriever, scores):
    class Bad:
        def score(self, query, texts):
            return scores

    with pytest.raises(ValueError, match="Reranker"):
        Retriever(retriever.store, FakeEmbedder(), Bad()).search("retry", top_k=2)


def test_candidate_budget(retriever):
    with pytest.raises(ValueError, match="candidate_k"):
        retriever.search("retry", top_k=3, candidate_k=2)


def test_token_limit_checked_before_model_encode():
    adapter = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    adapter._spec = SPEC
    adapter._batch_size = 2

    def tokenizer(texts, **kwargs):
        assert kwargs["truncation"] is False
        return {"input_ids": [[0] * 257 for text in texts]}

    adapter._model = SimpleNamespace(tokenizer=tokenizer)
    with pytest.raises(ValueError, match="257 tokens"):
        adapter.encode(["long text"])
    assert adapter.encode([]).shape == (0, 3)


def test_embedding_adapter_batch_output():
    adapter = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    adapter._spec = SPEC
    adapter._batch_size = 2
    adapter._model = SimpleNamespace(
        tokenizer=lambda texts, **kwargs: {"input_ids": [[1, 2] for text in texts]},
        encode=lambda texts, **kwargs: np.array([[3, 4, 0] for text in texts]),
    )
    np.testing.assert_allclose(adapter.encode(["a", "b"]), [[0.6, 0.8, 0], [0.6, 0.8, 0]])


@pytest.mark.parametrize("token_count,expected", [(2, [0.2, 0.8]), (513, None)])
def test_cross_encoder_adapter(token_count, expected):
    from app.rag.reranker import CrossEncoderReranker

    adapter = CrossEncoderReranker.__new__(CrossEncoderReranker)
    adapter._max_tokens = 512

    def predict(pairs, **kwargs):
        assert pairs == [("query", "first"), ("query", "second")]
        return np.array([0.2, 0.8])

    adapter._model = SimpleNamespace(
        tokenizer=lambda *args, **kwargs: {"input_ids": [0] * token_count},
        predict=predict,
    )
    if expected is None:
        with pytest.raises(ValueError, match="token limit"):
            adapter.score("query", ["first", "second"])
    else:
        assert adapter.score("query", ["first", "second"]) == pytest.approx(expected)
    assert adapter.score("query", []) == []


def test_native_faiss_stays_out_of_model_process(retriever):
    import sys

    retriever.search("retry")
    assert "faiss" not in sys.modules


def test_build_timeout_becomes_explicit_error(monkeypatch):
    import subprocess

    from app.rag.faiss_process import build_index

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("worker", 60)

    monkeypatch.setattr("app.rag.faiss_process.subprocess.run", timeout)
    with pytest.raises(RuntimeError, match="deadline"):
        build_index(np.zeros((0, 3), dtype=np.float32))


def test_build_failure_does_not_expose_content(monkeypatch):
    from app.rag.faiss_process import build_index

    monkeypatch.setattr(
        "app.rag.faiss_process.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=-6, stderr=b"private document"),
    )
    with pytest.raises(RuntimeError, match="exit code -6") as error:
        build_index(np.zeros((0, 3), dtype=np.float32))
    assert "private document" not in str(error.value)
