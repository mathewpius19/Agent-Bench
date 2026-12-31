# AgentBench

**Run, trace and verify LLM agent answers over a team's own documents and data.**

AgentBench shows how a company can put an LLM agent in front of its documents and
data without taking its answers on trust. An agent answers each question by
searching the team's documents and calling read-only tools for its data. A
second, independent model checks the answer before the user sees it. Every step
is traced with its timing, tokens and cost, and the same pipeline is scored
offline against versioned test cases.

## What it gives a team

- **Grounded answers.** Every claim cites a retrieved passage or a tool result.
- **Verification before release.** A deterministic verifier and an LLM judge both
  review the answer. A rejected answer is retried once with the judge's remarks.
  If it is rejected again, it is shown flagged "needs review" with the judge's
  reasons, never as correct.
- **The team's own standards.** A manager-approved guide per team tells the judge
  what a good answer looks like. Lessons from reviewed mistakes are added to it.
- **Full traceability.** Every retrieval, model call, tool call and judge review
  is a span in a trace, with timing, tokens and real cost.
- **Measured quality.** Eval runs report accuracy, reliability across repeats,
  judge consistency and cost, and compare configurations side by side.

The platform does not depend on a domain. A team brings Markdown or text
documents, data exposed through read-only JSON tools, a rule pack and a guide.
Two example domains ship with it: **accounting-close** (close policies and a
SQLite general ledger) and **engineering-docs** (service runbooks and mock
service metrics).

## Architecture

```mermaid
flowchart TD
    U[User] --> API[API]
    API --> GATE[Review gate]
    GATE --> AGENT{Agent}
    AGENT -->|graph| SUP[Supervisor]
    AGENT -->|baseline| RAG[Plain RAG]
    SUP --> RET[Retrieve]
    SUP --> TOOLS[Tools]
    TOOLS --> REG[Tool registry]
    REG --> DATA[(Data)]
    SUP --> SYN[Synthesize]
    SUP --> VER[Verify]
    VER -->|repair| SYN
    SUP --> GATE
    RAG --> GATE
    GATE --> JUDGE[Judge]
    JUDGE -->|retry| AGENT
    JUDGE -->|pass| OK[Answer]
    JUDGE -->|fail x2| HOLD[Review]
    API -.-> OBS[(Traces)]
    EVAL[Evals] --> GATE
    MCP[MCP] --> REG
```

How a question is answered (within a conversation of up to 5 questions, a
follow-up is first rewritten into a standalone question using the earlier turns;
a message starting with "start over" clears the conversation):

1. **Retrieve.** The question is matched against the corpus index, and the top
   passages become evidence with citation IDs. BM25 keyword results and vector
   results are merged by rank, then a cross-encoder reranker picks the top 5.
   `RETRIEVAL_MODE=vector` turns keyword search off, and `RERANK=false` turns
   the reranker off.
2. **Use tools.** The tool agent calls registered, read-only tools, up to 4 per
   task. Figures such as balances and percentage changes are computed in code,
   not by the model.
3. **Synthesize.** The model writes a structured answer that may cite only the
   evidence it was given, or says the evidence is not enough.
4. **Verify.** Deterministic checks: every citation exists, no superseded
   document is cited, and every number appears in the evidence. A failed draft
   gets one repair.
5. **Judge.** An independent model checks each claim against the evidence and
   the answer against the team's guide. It accepts, retries once, or holds.
6. **Record.** The trace and the result are saved, and the UI streams every step
   live.

The routing between steps is code, not a model decision, so every run takes a
path that can be inspected and tested. The **baseline agent** (retrieve once,
answer once) runs on the same data as the control group, so the value of tools,
verification and the judge can be measured against plain RAG.

| Component | Location | Role |
|---|---|---|
| Agents | `app/agents/` | LangGraph supervisor and nodes, baseline RAG, verifier |
| Retrieval | `app/rag/` | Chunking, pinned embeddings, versioned FAISS indexes, BM25 keyword search, reranker |
| Tools | `app/tools/` | Tool registry, demo ledger, mock service metrics |
| Models | `app/llm/` | OpenRouter and Ollama adapters, prompts, usage and cost |
| Evaluation | `app/evaluation/` | Rules, rule packs, LLM judge, review gate, eval runner, reports |
| Telemetry | `app/telemetry/` | Spans and traces (identifiers and numbers only, no content) |
| API | `app/api/` | Task, trace, corpus, rule pack and ledger routes |
| MCP server | `app/mcp/` | The ledger tools over the Model Context Protocol |
| Web UI | `web/` | Run, Traces, Ledger and How to ask pages |
| Team guides | `judge_guides/` | One manager-approved guide per team for the judge (see its README) |
| Eval data | `datasets/`, `examples/rulepacks/` | Versioned test cases and rule packs per corpus |

## Getting started

Requires Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/), and Node 20.19 or later for the UI.

```sh
make setup                            # install dependencies
cp .env.example .env                  # set LLM_PROVIDER and LLM_MODEL
export OPENROUTER_API_KEY=...         # never commit it
make seed-ledger                      # build the demo ledger
make ingest CORPUS=accounting-close   # build a corpus index
make web && make serve                # UI and API at http://127.0.0.1:8000
```

Every document in `data/corpora/<name>/docs/` starts with the same header:

```md
# Cash reconciliation policy

Status: active
```

`Status` is `active`, `draft` or `superseded by <document>`. Only active documents
are indexed, so an outdated or unapproved rule is never retrieved. Ingestion
rejects a document without this header, and warns when two active documents look
like versions of the same one.

Run an eval with the judge, 3 repeats per case:

```sh
uv run --extra rag python -m scripts.run_evals --dataset datasets/accounting-close/core.jsonl \
    --pack examples/rulepacks/accounting-close.yaml --corpus accounting-close \
    --agent graph --judge --repeats 3
```

Each run writes `report.md`, `results.jsonl` and `manifest.json` to
`reports/evals/<run_id>/`. Before trusting a report, check that it shows 0 judge
errors: a failed judge call adds no check. Compare two runs on the same dataset:

```sh
uv run python -m scripts.compare_runs reports/evals/<run_a> reports/evals/<run_b>
```

Checks (lint, types, offline tests): `make check`.

## Results

| | Vector | Hybrid + reranker |
|---|---|---|
| Right passage in top 5 (54 questions) | 36 | 49 |
| Core answers passed (75 questions x 3) | 63% | 72% |
| Holdout answers passed (22 questions x 3) | 45% | 64% |

Most of the gain is on exact codes, IDs and amounts; other core questions scored
about the same overall, with some types higher and some lower. Measured at tag
frozen-retrieval-comparison, before later small changes to two documents and the
ledger tool. Small synthetic dataset, graded by automated checks and an LLM judge,
not yet compared with human grading.
