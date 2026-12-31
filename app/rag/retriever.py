"""Retrieve scored evidence with source metadata and optional reranking."""

from typing import Any, Literal, Protocol

import numpy as np

from app.rag.embeddings import Embedder
from app.rag.index import Chunk, FaissStore, validate_chunks, validate_search
from app.rag.keyword_index import KeywordIndex

RetrievalMode = Literal["vector", "hybrid"]
CANDIDATES = 20  # taken from each search before the lists are combined or reranked


class Reranker(Protocol):
    """Scores align with candidate order; higher means more relevant."""

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class Retriever:
    def __init__(
        self,
        store: FaissStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        mode: RetrievalMode = "vector",
    ) -> None:
        if store.spec != embedder.spec:
            raise ValueError("Query embedder must match indexed model and revision")
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.mode = mode
        if mode == "hybrid":
            _ = store.keyword  # an index without keyword data fails here, not on a search

    @classmethod
    def build(
        cls, chunks: list[Chunk], embedder: Embedder, mode: RetrievalMode = "vector"
    ) -> "Retriever":
        records = validate_chunks(chunks)
        # "search_text" is what both searches index when it differs from the stored text.
        texts = [str(record.pop("search_text", record["text"])) for record in records]
        vectors = embedder.encode(texts)
        store = FaissStore(records, vectors, embedder.spec, KeywordIndex(texts))
        return cls(store, embedder, mode=mode)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
        candidate_k: int | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be blank")
        validate_search(top_k, min_score)
        hybrid = self.mode == "hybrid"
        if hybrid and min_score is not None:
            raise ValueError(
                "min_score is not supported in hybrid mode: it would drop keyword matches"
            )
        fetch_k = candidate_k
        if fetch_k is None:
            fetch_k = top_k if self.reranker is None else max(CANDIDATES, top_k)
        validate_search(fetch_k, None)
        if fetch_k < top_k:
            raise ValueError("candidate_k must be at least top_k")
        if not self.store.count:
            return []
        vector = self.embedder.encode([query])
        evidence = (
            self.store.hybrid_search(query, vector, max(CANDIDATES, fetch_k))
            if hybrid
            else self.store.search(vector, fetch_k, min_score)
        )
        if self.reranker is not None and evidence:
            scores = self.reranker.score(query, [str(item["text"]) for item in evidence])
            if len(scores) != len(evidence) or not np.isfinite(scores).all():
                raise ValueError("Reranker must return one finite score per candidate")
            for item, score in zip(evidence, scores, strict=True):
                item["rerank_score"] = float(score)
            evidence.sort(key=lambda item: (-item["rerank_score"], item["chunk_id"]))
        return evidence[:top_k]
