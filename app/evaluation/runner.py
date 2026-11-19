"""Run an eval suite: every case x N repeats -> results.jsonl + manifest.json.

AI-written plumbing. The runner records raw check results only. Pass/fail
policy (what counts as a passed case) and aggregation live in metrics.py.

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

from app.api.schemas import TaskResponse
from app.core.ids import new_id
from app.evaluation.dataset import Dataset, PlannedCase
from app.evaluation.rules import evaluate
from app.evaluation.subject import build_subject, describe
from app.telemetry.events import TraceEvent


@dataclass(frozen=True)
class AgentRun:
    task: TaskResponse
    events: list[TraceEvent]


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
) -> RunOutput:
    if config.repeats < 1 or config.concurrency < 1:
        raise ValueError("repeats and concurrency must be at least 1")
    run_id = new_id("eval")
    started = now()
    gate = asyncio.Semaphore(config.concurrency)

    async def one(index: int, item: PlannedCase, repeat: int) -> dict[str, Any]:
        corpus = item.case.corpus or config.corpus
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
        }
        async with gate:
            try:
                result = await agent.run(item.case.question, corpus, item.case.fixture)
            except Exception as exc:  # noqa: BLE001 - one broken case must not stop the run
                return {
                    **record,
                    "status": "runner_error",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "checks": [],
                }
        task = result.task
        subject = build_subject(
            task, result.events, config.chunk_texts, config.evidence, item.case.question
        )
        checks = evaluate(list(item.checks), subject)
        return {
            **record,
            **describe(subject),
            "task_id": task.task_id,
            "trace_id": task.trace_id,
            "error": task.error,
            "model": task.usage.model,
            "prompt_version": task.prompt_version,
            "latency_ms": task.usage.latency_ms,
            "input_tokens": task.usage.input_tokens,
            "output_tokens": task.usage.output_tokens,
            "cost_usd": task.usage.estimated_cost_usd,
            "checks": [
                {**asdict(result), "params": _params(check)}
                for check, result in zip(item.checks, checks, strict=True)
            ],
        }

    jobs = [
        one(index, item, repeat)
        for index, item in enumerate(planned)
        for repeat in range(1, config.repeats + 1)
    ]
    records = sorted(await asyncio.gather(*jobs), key=lambda r: (r["case_index"], r["repeat"]))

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
        **config.extra,
    }
    _write(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    errors = sum(1 for r in records if r["status"] == "runner_error")
    return RunOutput(run_id, directory, len(records), errors)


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
