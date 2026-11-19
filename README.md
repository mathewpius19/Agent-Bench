# AgentBench

AgentBench provides evidence retrieval and model-response infrastructure for
engineering assistants whose answers need to be inspected and evaluated. It
connects retrieved passages to their source documents and revisions, preserves
model-reported usage, and prepares evidence-constrained answer prompts.

An assistant can produce a plausible answer while citing the wrong source,
using an outdated document, or omitting the measurements needed to investigate
its behavior. AgentBench makes those inputs and outputs explicit so downstream
verification and evaluation can operate on recorded evidence.

## Implemented capabilities

- Load local UTF-8 Markdown/text documents and split them into overlapping chunks.
- Assign document identities, content hashes, and revision-specific chunk IDs.
- Encode text with a pinned `all-MiniLM-L6-v2` model and reject inputs exceeding
  its token limit instead of silently truncating evidence.
- Retrieve scored passages using normalized vectors and exact FAISS inner-product search.
- Save and restore versioned index snapshots with metadata and checksum validation.
- Optionally rerank candidates with a pinned cross-encoder adapter.
- Build versioned system/user messages carrying the question and source evidence.
- Parse Ollama replies into immutable response records with model identity,
  token counts, duration, and finish reason. Missing usage remains unknown (`None`).

**Current scope:** retrieval, prompt construction, and response parsing are
implemented. A live LLM client, end-to-end answer generation, citation verification,
agent orchestration, evaluation scoring, HTTP task execution, and deployment are
not yet part of this release. Similarity scores and prompt instructions do not
establish answer correctness or groundedness.

## Architecture

```mermaid
flowchart TD
    D[Markdown / text] --> L[Loader and document metadata]
    L --> C[Overlapping chunks and citation IDs]
    C --> E[Pinned MiniLM embeddings]
    E --> I[FAISS snapshot and metadata]
    Q[Question] --> QE[Same embedding configuration]
    QE --> S[Exact cosine search]
    I --> S
    S --> R[Optional cross-encoder reranking]
    R --> H[Ranked evidence with source metadata]
    H --> P[Versioned answer-message builder]
    Q --> P
    O[Ollama response JSON] --> U[Immutable text and usage record]
```

The message builder and response parser are boundaries for the next layer; the
repository does not yet connect them with a live generation request.

| Module | Responsibility |
|---|---|
| `app/rag/loader.py`, `documents.py`, `chunker.py`, `ingestion.py` | Read text and preserve identity, revision, and chunk provenance |
| `app/rag/embeddings.py` | Pinned model configuration, input limits, batched normalized vectors |
| `app/rag/index.py`, `faiss_worker.py` | Exact vector search and persistent snapshots in an isolated native process |
| `app/rag/retriever.py`, `reranker.py` | Query validation, ranked evidence, optional second-stage scoring |
| `app/llm/prompts.py` | Versioned evidence-constrained prompts and JSON payload construction |
| `app/llm/client.py` | Response record and Ollama JSON parsing; adapter interface |
| `scripts/ingest.py`, `search.py` | Build and query a local corpus |

## Quick start

Requires Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/mathewpius19/Agent-Bench.git
cd Agent-Bench
uv sync --locked --extra rag
uv run --locked --extra rag python -m scripts.ingest --source data/docs --index data/index
uv run --locked --extra rag python -m scripts.search "How many retry attempts does inventory allow?" --top-k 2
```

The first model load may download public weights. Pass `--local-files-only` to
both scripts once the pinned model is cached. No API key is needed for retrieval.
The bundled documents are synthetic service fixtures. Indexes are generated
locally and excluded from Git.

Search returns JSON records containing:

```json
{
  "chunk_id": "<document-hash>:<revision-hash>:chars-v1:600:100:0",
  "document_id": "<document-hash>",
  "source": "/absolute/path/to/inventory.md",
  "content_sha256": "<revision-hash>",
  "chunk_index": 0,
  "text": "The inventory service permits three total attempts...",
  "score": 0.64
}
```

This is an illustrative output shape, not a benchmark result. Higher cosine
scores indicate greater embedding similarity, not confidence in correctness.

## Design decisions and limits

- **Reproducible embedding space.** Model name, immutable revision, dimension,
  token limit, normalization, and encoding strategy must match at build/query time.
- **Explicit token limits.** MiniLM produces 384-dimensional vectors and accepts
  at most 256 tokens with the pinned configuration. Character chunks are checked
  by the tokenizer; oversized chunks or questions raise errors.
- **Exact search baseline.** Normalized vectors plus `IndexFlatIP` give cosine
  similarity without approximate-index training. Native search is linear in
  corpus size. Optional thresholds need calibration on relevant labeled data.
- **Stable provenance.** Document IDs hash resolved paths; content hashes identify
  text revisions. Chunk IDs include revision, splitting settings, and position.
  Moving files changes their identities; this is a local-corpus design.
- **Whole-corpus snapshots.** Rebuilding creates a complete new generation and
  atomically replaces `CURRENT`. Changed/deleted files are reflected in the new
  snapshot. Incremental indexing and automatic old-snapshot cleanup are not implemented.
- **Artifact integrity.** Metadata and vector files have checksums and compatibility
  checks. These detect corruption; only load FAISS artifacts from trusted sources.
- **Native process isolation.** macOS FAISS/PyTorch wheels can load conflicting
  OpenMP runtimes. FAISS runs in a short-lived subprocess with a 60-second deadline.
  This avoids sharing their native runtimes, at the cost of process startup and
  index serialization/loading per operation. A persistent worker is a future
  throughput optimization; subprocess isolation is not a security sandbox.
- **Optional reranking.** Cosine scores remain separate from cross-encoder logits.
  A cross-encoder must be explicitly configured with pinned weights. Adapter
  behavior is tested; no reranker-quality comparison is claimed.
- **Prompt boundaries.** Retrieved text stays in the user JSON payload. System
  instructions request grounded answers and citation IDs, but downstream validation
  is still required. Evidence is untrusted data.

## Tests

```sh
make check
# Enable the real-model integration case after caching the pinned model:
AGENTBENCH_REAL_MODEL=1 HF_HUB_OFFLINE=1 uv run --locked --extra rag pytest tests/integration/test_local_rag.py -q
```

The default suite uses known vectors, fake model outputs, and real FAISS to test
chunking/provenance, scoring, persistence failures, model mismatches, native-worker
failures, reranking boundaries, prompt construction, and response parsing. The
opt-in test covers document loading through actual MiniLM embeddings and retrieval
of the expected source after saving/reloading an index. CI runs the offline suite.

## References

- [Sentence Transformers API](https://sbert.net/docs/package_reference/sentence_transformer/model.html)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FAISS metrics](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
