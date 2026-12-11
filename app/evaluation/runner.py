"""Run an eval suite: every case x N repeats -> results.jsonl + manifest.json.

AI-written plumbing. The runner records raw check results only. Pass/fail
policy (what counts as a passed case) and aggregation live in metrics.py.

With a `judge` (app/evaluation/judges.py), each answer is also graded against its
team's guide. A rejected answer is retried once with the judge's remarks; if the
retry is rejected too, the run's status becomes needs_review. Every attempt is
kept under `attempts`, so the first answer and the judge's remarks stay visible.

Cases that share a `conversation` id run as one conversation, in file order, per
repeat: each follow-up is rewritten with the earlier turns, sees them as context
and gets their tool outputs as evidence (app/agents/conversation.py), exactly as
in the task API. Conversations run in parallel; their turns never do.

Output: <out_dir>/<run_id>/
  results.jsonl   one line per (case, repeat), sorted
  manifest.json   everything needed to reproduce or audit the run
"""

import asyncio
import json
import os
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from app.agents import conversation as conv
from app.agents.conversation import Turn, split_reset
from app.core.ids import new_id
from app.evaluation.dataset import Dataset, PlannedCase
from app.evaluation.judges import Judge
from app.evaluation.review import AgentRun, Attempt, answer_with_review, final_status
from app.evaluation.rules import evaluate
from app.evaluation.subject import build_subject, describe
from app.telemetry.persistence import TraceStore


class Agent(Protocol):
    """Anything that answers one question and returns its response and trace."""

    @property
    def description(self) -> dict[str, Any]: ...

    async def run(self, question: str, corpus: str, fixture: str = "baseline") -> AgentRun: ...


@dataclass
class RunConfig:
    corpus: str
    corpus_generation: str
    chunk_texts: Mapping[str, str]
    pack_ref: str
    repeats: int = 1
    concurrency: int = 4
    evidence: str = "retrieved"
    # With a judge: retry once with the judge's remarks when it rejects an answer.
    judge_retry: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunOutput:
    run_id: str
    directory: Path
    records: int
    runner_errors: int


async def run_suite(
    planned: list[PlannedCase],
    dataset: Dataset,
    agent: Agent,
    config: RunConfig,
    out_dir: str | Path,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    judge: Judge | None = None,
    traces: TraceStore | None = None,
) -> RunOutput:
    """`traces`: where the agent saves traces, so judge spans are added to them."""
    if config.repeats < 1 or config.concurrency < 1:
        raise ValueError("repeats and concurrency must be at least 1")
    run_id = new_id("eval")
    started = now()
    gate = asyncio.Semaphore(config.concurrency)

    async def one(
        index: int, item: PlannedCase, repeat: int, turns: list[Turn] | None = None
    ) -> dict[str, Any]:
        """One case. With `turns` (a conversation's earlier turns), the case is the
        next turn: rewritten with them, and appended to them when it finishes."""
        corpus = item.case.corpus or config.corpus
        message = question = item.case.question
        run_kwargs: dict[str, Any] = {}
        turn_fields: dict[str, Any] = {}
        rewrite_cost: float | None = None
        if turns is not None:
            cleared, message = split_reset(item.case.question)
            if cleared:
                turns.clear()
            standalone, rewrite_cost = await conv.rewrite(message, turns, getattr(agent, "llm"))
            question = standalone or message
            run_kwargs = {
                "conversation": conv.context(turns) or None,
                "carried": conv.carried_calls(turns) or None,
            }
            turn_fields = {
                "conversation": item.case.conversation,
                "turn": len(turns) + 1,
                "standalone_question": standalone,
                "cleared": cleared,
                "rewrite_cost_usd": rewrite_cost,
            }
        record: dict[str, Any] = {
            "run_id": run_id,
            "case_index": index,
            "case_id": item.case.case_id,
            "category": item.case.category,
            "scenario": item.case.scenario,
            "tags": list(item.case.tags),
            "repeat": repeat,
            "question": item.case.question,
            "corpus": corpus,
            "fixture": item.case.fixture,
            **turn_fields,
        }

        def checks_for(attempt: Attempt) -> list[dict[str, Any]]:
            """Deterministic checks, then (with a judge) the judge's checks."""
            results = evaluate(list(item.checks), attempt.subject)
            checks = [
                {**asdict(outcome), "params": _params(check)}
                for check, outcome in zip(item.checks, results, strict=True)
            ]
            return checks + (attempt.judgment.checks() if attempt.judgment else [])

        try:
            attempts = await answer_with_review(
                question,
                lambda asked: agent.run(asked, corpus, item.case.fixture, **run_kwargs),
                # Checks see the question the task ran on (a conversation turn's
                # rewrite), never the judge's remarks.
                lambda run: build_subject(
                    run.task, run.events, config.chunk_texts, config.evidence, question
                ),
                judge,
                corpus,
                reference=item.case.reference,
                retry=config.judge_retry,
                traces=traces,
                gate=gate,
            )
        except Exception as exc:  # noqa: BLE001 - one broken case must not stop the run
            if turns is not None:
                turns.append(
                    {
                        "question": message,
                        "asked": question,
                        "status": "failed",
                        "answer": None,
                        "tool_calls": [],
                    }
                )
            return {
                **record,
                "status": "runner_error",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "checks": [],
            }

        final = attempts[-1]
        task, judgment = final.run.task, final.judgment
        tasks = [a.run.task for a in attempts]
        if turns is not None:
            judged = task.model_copy(update={"status": final_status(attempts)})
            turns.append(conv.record(message, question, judged))
        cost = _total(t.usage.estimated_cost_usd for t in tasks)
        return {
            **record,
            **describe(final.subject),
            # The judge is the last gate: a rejected answer is never reported as correct.
            "status": final_status(attempts),
            "agent_status": task.status,
            "task_id": task.task_id,
            "trace_id": task.trace_id,
            "error": task.error,
            "model": task.usage.model,
            "prompt_version": task.prompt_version,
            # Totals over every attempt: the real cost of getting the final answer.
            "latency_ms": _total(t.usage.latency_ms for t in tasks),
            "input_tokens": _total(t.usage.input_tokens for t in tasks),
            "output_tokens": _total(t.usage.output_tokens for t in tasks),
            "cost_usd": cost + rewrite_cost if cost is not None and rewrite_cost else cost,
            "checks": checks_for(final),
            **({"judge": judgment.as_record()} if judgment is not None else {}),
            "attempts": [
                {
                    "attempt": a.number,
                    "trace_id": a.run.task.trace_id,
                    "status": a.run.task.status,
                    "answer": a.run.task.answer,
                    "judge_passed": a.judgment.passed if a.judgment else None,
                    "remarks": a.judgment.feedback() if a.judgment else "",
                    # Which team-guide expectations the judge marked unmet: compared
                    # across repeats to see where the judge is inconsistent.
                    "unmet": [
                        e["expectation"]
                        for e in (a.judgment.expectations or [] if a.judgment else [])
                        if e["result"] == "not_met"
                    ],
                    "judge_cost_usd": a.judgment.cost_usd if a.judgment else None,
                }
                for a in attempts
            ],
        }

    singles: list[tuple[int, PlannedCase]] = []
    conversations: dict[str, list[tuple[int, PlannedCase]]] = {}
    for index, item in enumerate(planned):
        if item.case.conversation:
            conversations.setdefault(item.case.conversation, []).append((index, item))
        else:
            singles.append((index, item))

    async def converse(items: list[tuple[int, PlannedCase]], repeat: int) -> list[dict[str, Any]]:
        turns: list[Turn] = []
        return [await one(index, item, repeat, turns) for index, item in items]

    repeats = range(1, config.repeats + 1)
    jobs = [one(index, item, repeat) for index, item in singles for repeat in repeats]
    chats = [converse(items, repeat) for items in conversations.values() for repeat in repeats]
    done = await asyncio.gather(asyncio.gather(*jobs), asyncio.gather(*chats))
    flat = [*done[0], *(record for chat in done[1] for record in chat)]
    records = sorted(flat, key=lambda r: (r["case_index"], r["repeat"]))

    directory = Path(out_dir) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    _write(
        directory / "results.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
    )
    manifest = {
        "run_id": run_id,
        "started_at": started.isoformat(),
        "finished_at": now().isoformat(),
        "git": _git_state(),
        "agent": agent.description,
        "rulepack": config.pack_ref,
        "corpus": {"name": config.corpus, "generation": config.corpus_generation},
        "dataset": {
            "path": str(dataset.path),
            "sha256": dataset.sha256,
            "cases": len(dataset.cases),
        },
        "repeats": config.repeats,
        "concurrency": config.concurrency,
        "evidence": config.evidence,
        "records": len(records),
        "judge": judge.description if judge is not None else None,
        "judge_retry": config.judge_retry if judge is not None else None,
        **config.extra,
    }
    _write(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    errors = sum(1 for r in records if r["status"] == "runner_error")
    return RunOutput(run_id, directory, len(records), errors)


def _total(values: Any) -> Any:
    """Sum, or None when any attempt did not report the value."""
    items = list(values)
    return None if any(v is None for v in items) else sum(items)


def _params(check: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in check.items() if k not in ("rule", "severity")}


def load_results(directory: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a finished run back: (manifest, records)."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    lines = (directory / "results.jsonl").read_text("utf-8").splitlines()
    return manifest, [json.loads(line) for line in lines if line]


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(dirty)}
