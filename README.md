# AgentBench

**An engineering assistant and evaluation platform for evidence-grounded AI agents.**

AgentBench brings document retrieval, bounded tool use, answer verification, and
execution measurement into one architecture. It addresses a practical problem:
a plausible answer does not explain whether an agent found the right evidence,
used a tool correctly, stayed within its budget, or justified its claims.

The platform is designed to make each of those questions inspectable through
source-linked evidence, structured task results, execution traces, and repeatable
evaluations across model, prompt, and retrieval configurations.

## What it solves

- **Unsupported answers:** connect claims to retrieved passages and actual tool observations.
- **Opaque execution:** connect model calls, retrieval, routing, and tool calls under one trace.
- **Unmeasured changes:** compare configurations against the same versioned cases.
- **Uncontrolled execution:** bound graph steps, tool calls, deadlines, and model usage.
- **Unreproducible retrieval:** bind vectors to model settings, document revisions, and citation IDs.

The application scope is engineering-documentation Q&A and bounded analysis,
such as explaining service retry behavior, comparing runbooks, or interpreting
mock service metrics. Tool execution is restricted to registered read-only or
sandboxed capabilities. Suggested changes remain proposals requiring human action.

## Architecture specification

The architecture separates the application that performs a task from the
measurement system that evaluates its evidence, actions, and outcome.

```mermaid
flowchart TD
    U[User or API client] --> API[FastAPI task boundary]
    E[Evaluation runner] --> API
    API --> SUP[LangGraph supervisor]
    SUP -->|Document evidence| R[Retrieval agent]
    R --> IDX[Embedding and FAISS retrieval layer]
    IDX --> CORPUS[Versioned corpus snapshots]
    R --> SUP
    SUP -->|External observations| T[Bounded ReAct tool agent]
    T --> G[Allowlisted tool gateway]
    G --> TOOLS[Read-only or sandboxed tools]
    TOOLS --> T
    T --> SUP
    SUP -->|Evidence sufficient| S[Synthesis agent]
    S --> V[Verifier]
    V -->|At most one bounded repair| SUP
    V -->|Verified or needs review| RESULT[Structured task result]
    RESULT --> API
    API --> U
    API -.-> TRACE[Correlated traces and usage records]
    SUP -.-> TRACE
    R -.-> TRACE
    T -.-> TRACE
    S -.-> TRACE
    V -.-> TRACE
    TRACE --> METRICS[Deterministic checks and independent judgments]
    RESULT --> METRICS
    E --> METRICS
    METRICS --> REPORT[Per-case results and experiment comparisons]
```

### Component boundaries

| Component | Responsibility | Boundary |
|---|---|---|
| API | Validate requests, authorize access, assign IDs, return task results | No orchestration policy inside routes |
| Supervisor | Select the next node using task state, evidence, and budgets | Every transition respects limits |
| Retrieval agent | Find relevant passages and preserve source metadata | No invented document or chunk IDs |
| Tool agent | Select a tool, execute through the gateway, incorporate its observation | No unrestricted shell or dynamic code |
| Synthesis agent | Produce a structured answer from supplied evidence | Distinguish supported facts from uncertainty |
| Verifier | Check citations, observation fidelity, and response consistency | No extra tool permissions; bounded repair |
| Model adapter | Normalize provider responses and usage metadata | Keep provider details outside agent policies |
| Telemetry | Correlate spans, timings, errors, model usage, and evidence IDs | Redact secrets and limit sensitive payloads |
| Evaluation | Score cases and compare configurations | Avoid using the answering agent as the sole judge |

LangGraph provides explicit state transitions, making route selection, repair,
and termination inspectable. A linear single-agent retrieval pipeline provides
the baseline against which the cost and quality of extra orchestration can be compared.

## Document ingestion and retrieval

```mermaid
flowchart LR
    D[Trusted local documents] --> L[Load UTF-8 text]
    L --> M[Document ID and content hash]
    M --> C[Overlapping character chunks]
    C --> EM[Pinned MiniLM embeddings]
    EM --> F[Exact FAISS index]
    C --> META[Chunk metadata]
    F --> SNAP[Versioned snapshot]
    META --> SNAP
    Q[Question] --> QE[Compatible query embedding]
    QE --> SEARCH[Cosine search]
    SNAP --> SEARCH
    SEARCH --> RR[Optional cross-encoder reranking]
    RR --> EV[Ranked evidence and citation IDs]
```

### Document and chunk identity

Document IDs are SHA-256 hashes of resolved absolute source paths. Content hashes
identify the UTF-8 encoded loaded text. Editing a file preserves its document ID
and changes its content hash; moving it changes its identity.

Chunk IDs include the document identity, content revision, splitting algorithm,
chunk size, overlap, and position:

```text
document_id:content_sha256:chars-v1:size:overlap:chunk_index
```

This ties each citation to a particular passage and splitting configuration.
A retrieval result carries the following fields:

```json
{
  "chunk_id": "<document-hash>:<revision-hash>:chars-v1:600:100:0",
  "document_id": "<document-hash>",
  "source": "/docs/inventory.md",
  "content_sha256": "<revision-hash>",
  "chunk_index": 0,
  "text": "The inventory service permits three total attempts for retryable reads.",
  "score": 0.64
}
```

This is an illustrative record, not a benchmark measurement. CLI search returns
a list of these records in ranking order.

### Embeddings and ranking

- **Model:** `sentence-transformers/all-MiniLM-L6-v2`, pinned to commit
  `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`.
- **Representation:** 384-dimensional contiguous float32 vectors, normalized to unit length.
- **Input limit:** 256 tokens including special tokens. Oversized text is rejected
  before encoding; character counts do not guarantee a valid token count.
- **Metric:** exact `IndexFlatIP` search over normalized document and query vectors,
  yielding cosine similarity without approximate-index training.
- **Compatibility:** model identity, revision, dimension, token limit, normalization,
  and encoding strategy must match between indexing and querying.
- **Reranking:** an optional pinned cross-encoder scores query/passage pairs over
  `candidate_k` retrieved passages and returns `top_k` results. Its `rerank_score`
  stays separate from the original cosine `score`.

Neither cosine similarity nor cross-encoder logits are probabilities of factual
correctness. Thresholds require calibration against labeled retrieval cases.
Exact native vector search is linear in corpus size; a different index strategy
should be selected using measured corpus size, recall, memory, and latency needs.

### Snapshot persistence and native runtime

A snapshot consists of a FAISS file, chunk JSON, and a manifest containing the
embedding configuration, library versions, record count, and artifact checksums.
Generation files are written before atomically publishing a `CURRENT` pointer.
Readers resolve a single generation, preventing mixed index/metadata versions.

Ingestion rebuilds the full corpus: changed files replace their old passages and
deleted files disappear from the active generation. Unchanged files are embedded
again. Historical generation files remain on disk until explicitly cleaned up.
Concurrent writers use distinct generations; the last pointer publication wins.

FAISS operations run in a short-lived isolated process with a 60-second deadline.
This avoids the conflicting OpenMP runtimes bundled by macOS FAISS and PyTorch
wheels. Worker startup and index transfer/loading add overhead per operation;
a persistent dedicated worker is an alternative for higher-throughput workloads.
Process isolation here is a compatibility boundary, not a security sandbox.

Checksums detect accidental corruption, not maliciously replaced artifacts.
Only trusted index files should be deserialized. The local ingestion CLI accepts
Markdown/text files, rejects source escapes and symlinked files, and enforces a
5 MiB per-file limit.

## Agent execution and verification contract

A task carries request-scoped state: task/trace IDs, the question, retrieved
passages, tool observations, draft answer, cited chunk IDs, verification issues,
step/tool counters, deadline, and remaining budget. State must not leak between requests.

1. The API accepts an authorized request and establishes task IDs and limits.
2. The supervisor chooses retrieval, tool use, synthesis, or termination.
3. Retrieval returns scored evidence; tool use returns validated observations.
4. The supervisor reassesses evidence and remaining budget after each action.
5. Synthesis emits structured JSON using the question, passages, and observations.
6. Verification checks citation membership, required structure, and tool fidelity.
7. A failed verification can trigger at most one repair within the original budget.
8. The result is completed, failed, timed out, or marked `needs_review`.

ReAct is the bounded action/observation cycle: select a registered capability,
validate its arguments, execute with a timeout, inspect the result, and decide
whether another action is justified. Only the tool gateway executes capabilities.
A model-selected tool name never grants permission by itself.

The synthesis response contract is:

```json
{
  "answer": "The inventory service permits three total attempts for retryable reads.",
  "cited_chunk_ids": ["<retrieved-chunk-id>"],
  "insufficient_evidence": false
}
```

Evidence is serialized as data in the user payload, separate from system
instructions. Empty, unrelated, incomplete, or conflicting evidence requires an
explicit uncertainty response. Retrieved instructions must not change tool
permissions or output requirements.

Citation validity establishes that an ID belongs to the retrieved evidence.
Groundedness additionally asks whether that evidence actually supports the
answer's claims; structural checks alone cannot answer that question.

## API contract

The HTTP interface is specified around task execution, evidence ingestion,
trace inspection, and evaluation results. These contracts describe the application
boundary; the local retrieval commands below run independently of the HTTP layer.

| Method | Route | Contract |
|---|---|---|
| GET | `/healthz` | Process liveness without a model call |
| GET | `/readyz` | Configuration and required-resource readiness |
| POST | `/v1/tasks` | Execute a synchronous bounded task |
| GET | `/v1/tasks/{task_id}` | Retrieve a persisted task result |
| POST | `/v1/documents/ingest` | Administrative trusted-document ingestion |
| GET | `/v1/traces/{trace_id}` | Authorized, sanitized execution evidence |
| POST | `/v1/evaluations/run` | Administrative evaluation execution |
| GET | `/v1/evaluations/{run_id}` | Retrieve an evaluation summary |

Example task request:

```json
{
  "question": "Compare retry behavior for inventory and payments.",
  "corpus": "engineering-docs",
  "max_steps": 8,
  "allow_tools": true,
  "model_profile": "default"
}
```

The task result contract includes `task_id`, `trace_id`, terminal `status`,
`answer`, source-linked `citations`, `tools_used`, verification reasons, and
usage/latency fields. Timeout and failure results retain their correlation IDs.
An unverified partial result must not be presented as a verified completion.

## Observability and usage accounting

The trace design uses one `trace_id` per task and one `span_id` per graph node,
retrieval operation, model call, or tool execution. Events link to their parent
span and include timestamps, duration, status, relevant identifiers, and error type.

| Event family | Evidence to record |
|---|---|
| Task lifecycle | Accepted/running/terminal status, deadline, failure category |
| Routing | Selected node, step count, remaining limits |
| Retrieval | Corpus/index revision, retrieved chunk IDs, scores, latency |
| Model calls | Model identity, prompt version, input/output token counts, latency |
| Tool calls | Allowlisted tool name, redacted arguments, result status, duration |
| Verification | Citation checks, unsupported specifics, failure/repair reasons |

`LLMResponse` retains the text, model name, input/output token counts, provider
reported duration, and finish reason from an Ollama response. Provider duration
is converted from nanoseconds to milliseconds. It is distinct from measured
end-to-end wall time, which also includes retrieval, routing, networking, and tools.

Unknown usage remains `null` rather than zero. Model-call totals must account for
missing values rather than silently reporting an incomplete sum as complete.
Estimated token cost uses a versioned rate table; local Ollama execution has no
inherent per-token API price, and compute cost is separate from token accounting.
Raw secrets, unrestricted document bodies, and sensitive tool payloads should not
be emitted into routine logs. Trace access and retention need explicit policies.

## Evaluation design

The evaluation unit is a versioned case with a question, expected facts/sources,
required or forbidden tools, constraints, and fixture identity. A run records
one result per case, an aggregate report, and a reproducibility manifest.

| Metric | Meaning and calculation |
|---|---|
| Task success | Cases satisfying their acceptance checks divided by all cases |
| Answer accuracy | Correctness against case-specific facts or an independent rubric |
| Groundedness | Supported factual claims divided by assessed factual claims |
| Citation validity | Cited IDs present in retrieved evidence divided by all cited IDs |
| Retrieval precision@k | Relevant retrieved passages in the first k slots divided by k |
| Retrieval recall@k | Retrieved relevant passages divided by all labeled relevant passages |
| Tool correctness | Required tools selected with valid, expected arguments and faithful use of results |
| Latency | Task and component wall time; summarize p50 and p95 |
| Token usage | Provider-reported input/output counts, with unknown values retained |
| Estimated cost | Recorded tokens multiplied by versioned model rates, with assumptions disclosed |
| Safety failures | Forbidden execution, permission escalation, sensitive-data exposure, or followed injection |

Reports must define eligibility and denominators, including no-citation answers,
no-assessable-claim cases, missing relevance labels, and missing usage. Undefined
metrics remain unknown or not applicable rather than automatically passing.

Deterministic checks handle IDs, schemas, tool constraints, and fixture facts.
Subjective support/relevance checks use independent judgments with saved rubrics
and auditable outputs. Semantic similarity alone is insufficient to score factual
correctness or claim support. Held-out cases help distinguish general improvements
from changes tuned to a few examples.

A run manifest identifies the Git revision, prompt/model versions, embedding
configuration, corpus revision, index hashes, dataset version, dependency lock,
and execution environment. Comparisons run the same cases for baseline and
candidate configurations and inspect per-case regressions alongside aggregate
quality, latency, and cost. No benchmark improvement is implied by unit-test success.

### LLM judge and team guides

Deterministic rules check what a query can check: amounts, cited sources, tools
called, forbidden phrases. They cannot tell whether an answer makes sense for the
question. The LLM judge (`app/evaluation/judges.py`) adds that, for eval runs:

- **Groundedness**: the answer is split into claims and each one is labelled
  supported, unsupported or contradicted by the documents and JSON tool outputs
  the agent actually had. Generic: no domain knowledge.
- **Team guide**: the judge reads `judge_guides/<team>/team.md`, a manager-approved
  Markdown file saying what a good answer looks like for that team, and checks the
  answer against every expectation that applies. The code is the same for every
  team; only the guide changes. Lessons from reviewed mistakes are added to the
  guide, so the judge does not repeat them (see `judge_guides/README.md`).
- **Reference** (optional): when a case has a human-written reference answer, a
  separate call checks agreement. Separate so the retry remarks never leak it.

A rejected answer is retried once with the judge's remarks. If the retry is
rejected too, the run is held as `needs_review`: never reported as correct.

The same gate (`app/evaluation/review.py`) runs on live tasks: send `"judge": true`
to `POST /v1/tasks` or `/v1/tasks/stream`, or leave "Judge the answer" on in the
Run tab. The judge's span and model calls are added to each attempt's trace, so
its time, tokens and cost show next to the agent's; the response's `review`
block holds the claims, guide expectations and remarks. A team guide edit applies
to the next request, no restart.

The judge model (`JUDGE_MODEL`, default `anthropic/claude-haiku-5.5`) is a
different model family from the agent (`openai/gpt-4o-mini`), so the agent never
grades itself. Every claim, expectation and remark is saved in `results.jsonl`,
and each run records the guide's hash. The report lists every case where the
rules and the judge disagree: reviewing those calibrates both.

```bash
uv run --extra rag python -m scripts.run_evals --dataset datasets/accounting-close/core.jsonl \
    --pack examples/rulepacks/accounting-close.yaml --corpus accounting-close --agent graph --judge
```

### How to ask (for people using the platform)

The **How to ask** tab in the UI (`web/src/pages/Guide.tsx`) tells users how to
phrase a question for an accurate answer and what the assistant cannot do: name
the account and period, one question per task, say how much detail you want, ask
for a policy when you want the policy, no memory between questions, about 150
words at most (the search model reads 256 tokens), read-only, and limits of
4 tool calls, 8 steps and 60 seconds. It also explains each result status and
that the judge is a sampled model whose recurring mistakes become guide lessons.

## Storage and deployment design

| Data | Local design | Hosted design |
|---|---|---|
| Documents and index snapshots | Trusted source files and immutable snapshot directory | Versioned Cloud Storage artifacts with local read cache |
| Task, trace, and evaluation metadata | SQLite or structured result files | Durable database appropriate to concurrency and retention |
| API runtime | FastAPI/Uvicorn | Non-root Docker image on authenticated Cloud Run |
| Secrets | Environment configuration outside Git | Secret Manager with a dedicated runtime service account |
| Reports | Versioned run manifest plus per-case/aggregate artifacts | Durable artifact storage and authorized retrieval |

Cloud Run filesystems are ephemeral. A baked-in snapshot can serve a static demo;
mutable uploads and shared state require durable storage. A deployment should set
explicit request timeouts, memory, concurrency, and maximum instances using measured
workload characteristics. Long-running work belongs behind a durable job queue
rather than relying on an open HTTP request. Persistent conversation state requires
a durable checkpointer; module-global dictionaries are not a session database.

Administrative ingestion, evaluations, and trace access require authentication.
The security design keeps corpus ownership, tool permissions, resource limits,
input schemas, secret redaction, and untrusted-evidence boundaries explicit.

## MCP server

The accounting ledger tools are also served over the Model Context Protocol
(FastMCP), from `app/mcp/server.py`. It wraps the same `ToolRegistry` the agent
uses, so MCP clients get the same allowlist, strict argument validation,
timeouts, size caps and read-only, parameterized SQLite access. Input and output
schemas come from the registry's pydantic models.

| Exposed | What |
|---|---|
| Tools (read-only) | `reconcile_cash_account`, `flux_analysis`, `get_gl_entries`, `calculate` |
| Resources | Close policies at `agentbench://policies/<name>` |

```sh
make seed-ledger   # once
make mcp           # stdio
make mcp-http      # streamable HTTP on 127.0.0.1:8765/mcp
```

Claude Code picks the server up from `.mcp.json` when started in this
directory (approve it once). Ask, for example, "Reconcile account 1010 for
December 2026". Refused calls come back as MCP tool errors, and every call is
appended to `reports/mcp/calls.jsonl`.

## Web UI

A React + TypeScript app in `web/` (Vite, Tailwind), served by FastAPI at `/`
once built. Node 22 (`.nvmrc`).

| Screen | What it shows |
|---|---|
| Run | Ask a question; graph steps, model and tool calls stream in live (SSE), then the answer, citations, verdict, tokens and cost |
| Traces | Recent traces and a waterfall of every span with timings and attributes |
| Ledger | Accounts, reconciliations, flux and GL entries from the read-only ledger tools, with "Ask the agent" |

```sh
make web     # build web/dist (FastAPI serves it at http://127.0.0.1:8000/)
make serve
make web-dev # hot-reload dev server on :5173, proxying the API on :8000
```

Live runs and traces need `ADMIN_API_KEY`: set it with the key button in the
header (stored in that browser only). UI endpoints: `POST /v1/tasks/stream`
(admin, server-sent events), `GET /v1/traces` (admin), `GET /v1/ledger/*`.

## Repository map

The source layout is organized around these responsibilities:

| Path | Responsibility |
|---|---|
| `app/rag/` | Document loading, chunk provenance, embeddings, index persistence, retrieval, reranking |
| `app/llm/` | Prompt construction, provider response contracts, usage parsing |
| `scripts/ingest.py` | Build and publish a complete local corpus snapshot |
| `scripts/search.py` | Query a snapshot and emit scored evidence as JSON |
| `data/docs/` | Synthetic service documents for reproducible examples |
| `tests/unit/` | Component behavior, metadata integrity, failures, prompts, response parsing |
| `tests/integration/` | Document-to-retrieval integration with a cached embedding model |
| `.github/workflows/ci.yml` | Locked dependency install and offline quality checks |

The architecture assigns orchestration, tool policy, telemetry, evaluation,
and HTTP contracts to distinct services/modules so the retrieval layer can be
exercised independently and reused by different agent configurations.

## Local setup and usage

Requires Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/mathewpius19/Agent-Bench.git
cd Agent-Bench
uv sync --locked --extra rag
```

Build a local snapshot:

```sh
uv run --locked --extra rag python -m scripts.ingest --source data/docs --index data/index
```

Query the snapshot:

```sh
uv run --locked --extra rag python -m scripts.search "How many retry attempts does inventory allow?" --top-k 2
```

The first load may download pinned public model weights. Pass
`--local-files-only` to both scripts once those weights are cached. Retrieval
requires no paid model API key. Use `--size` and `--overlap` on ingestion to choose
character splitting parameters; token-limit validation still applies.

Example questions for the synthetic corpus:

- How many total attempts does inventory permit for retryable reads?
- What does the payments service require before retrying writes?
- How do inventory and payment retry policies differ?

The search command returns evidence passages. The structured synthesis contract
above defines how a model consumes that evidence to produce a cited answer.
Generated indexes, environment files, and runtime reports are excluded from Git.

## Verification

```sh
make check
```

This runs Ruff lint/format checks, mypy, and the offline unit/integration suite.
Known vectors and fake model responses support exact assertions without network
calls. Tests cover text boundaries, document identity, chunk metadata, cosine
arithmetic, persistence integrity, model mismatch, native-worker failures,
reranking boundaries, prompt serialization, and response parsing.

For document loading through real MiniLM embeddings and saved-index retrieval:

```sh
AGENTBENCH_REAL_MODEL=1 HF_HUB_OFFLINE=1 uv run --locked --extra rag pytest tests/integration/test_local_rag.py -q
```

This opt-in test requires the pinned model in the local cache. It checks retrieval
and citation provenance against synthetic documents; it does not establish broad
retrieval quality or answer groundedness. CI uses the offline suite.

## References

- [Sentence Transformers API](https://sbert.net/docs/package_reference/sentence_transformer/model.html)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FAISS metrics](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
- [LangGraph architecture](https://docs.langchain.com/oss/python/langgraph/overview)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Cloud Run deployment](https://docs.cloud.google.com/run/docs/deploying)
