"""Opt-in cached-model integration test; no network or paid model calls."""

import os

import pytest

from app.rag.documents import build_document
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.index import FaissStore
from app.rag.ingestion import chunk_with_metadata
from app.rag.retriever import Retriever


@pytest.mark.skipif(
    os.environ.get("AGENTBENCH_REAL_MODEL") != "1", reason="Opt-in cached model test"
)
def test_document_to_retrieved_citation(tmp_path):
    inventory = tmp_path / "inventory.md"
    inventory.write_text("The inventory service allows three retry attempts.", encoding="utf-8")
    payments = tmp_path / "payments.md"
    payments.write_text(
        "The payments service requires an idempotency key for writes.", encoding="utf-8"
    )
    chunks = []
    for path in (inventory, payments):
        chunks.extend(chunk_with_metadata(build_document(path), 200, 20))
    embedder = SentenceTransformerEmbedder(local_files_only=True)
    assert embedder.spec.dimension == 384
    retriever = Retriever.build(chunks, embedder)
    retriever.store.save(tmp_path / "index")
    restored = Retriever(FaissStore.load(tmp_path / "index", embedder.spec), embedder)
    hits = restored.search("How many retry attempts does the inventory service allow?", top_k=1)
    assert hits[0]["source"] == str(inventory.resolve())
    assert hits[0]["chunk_id"] == chunks[0]["chunk_id"]
    assert hits[0]["text"] == chunks[0]["text"]
    assert -1 <= hits[0]["score"] <= 1
