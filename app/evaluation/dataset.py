"""Eval datasets: JSONL cases validated before any model call. AI-written plumbing.

A case line:
  {"case_id": "eng-001", "category": "grounded-qa", "question": "...",
   "scenario": "payments-retry-limit",          # optional: reuse a pack scenario's checks
   "checks": [{"rule": "contains_fact", "any_of": ["two"]}],
   "reference": "Two total attempts.",          # optional: graded by the LLM judge
   "evidence": [{"source": "payments.md",       # optional: passages that answer it,
                 "quote": "two total attempts"}]}  # for retrieval precision/recall

Cases with the same "conversation" are the turns of one conversation, in file
order: each follow-up is rewritten with the earlier turns, as in the task API.

Checks for a case = pack category defaults + scenario checks + the case's own checks.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.evaluation.packs import SLUG, Check, RulePack


class DatasetError(ValueError):
    """The dataset or a case is malformed. Raised before any model call."""


class EvidenceLabel(BaseModel):
    """A passage that answers the case: its document and a verbatim quote.

    At most 100 characters, the chunk overlap, so the quote always lies whole
    inside one chunk. Scores retrieval (scripts/retrieval_eval.py); a test checks
    every quote still appears in its document.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*\.(md|txt)$")
    quote: str = Field(min_length=10, max_length=100)


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=SLUG)
    category: str | None = Field(default=None, pattern=SLUG)
    question: str = Field(min_length=1, max_length=2000)
    corpus: str | None = Field(default=None, pattern=SLUG)
    scenario: str | None = Field(default=None, pattern=SLUG)
    checks: list[Check] = Field(default_factory=list, max_length=50)
    tags: list[str] = Field(default_factory=list, max_length=20)
    # Mock world state for tool calls (app/tools/mock_metrics.py FIXTURES).
    fixture: str = Field(default="baseline", pattern=SLUG)
    # Human-written correct answer. The correctness judge grades against it.
    reference: str | None = Field(default=None, min_length=1, max_length=2000)
    # Turns sharing a conversation id run in order, with the earlier turns as context.
    conversation: str | None = Field(default=None, pattern=SLUG)
    # Passages that answer the question, for retrieval precision and recall.
    evidence: list[EvidenceLabel] = Field(default_factory=list, max_length=10)


@dataclass(frozen=True)
class Dataset:
    path: Path
    sha256: str
    cases: tuple[EvalCase, ...]


@dataclass(frozen=True)
class PlannedCase:
    """A case with its final check list, resolved against a rule pack."""

    case: EvalCase
    checks: tuple[dict[str, Any], ...]


def load_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    raw = path.read_bytes()
    cases: list[EvalCase] = []
    seen: set[str] = set()
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = EvalCase.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path.name}:{number}: not valid JSON ({exc.msg})") from exc
        except ValidationError as exc:
            raise DatasetError(f"{path.name}:{number}: {exc}") from exc
        if case.case_id in seen:
            raise DatasetError(f"{path.name}:{number}: duplicate case_id {case.case_id!r}")
        seen.add(case.case_id)
        cases.append(case)
    if not cases:
        raise DatasetError(f"{path.name}: no cases")
    return Dataset(path, hashlib.sha256(raw).hexdigest(), tuple(cases))


def plan_cases(dataset: Dataset, pack: RulePack) -> list[PlannedCase]:
    """Resolve every case's checks. Fails loudly on unknown scenarios or empty check lists."""
    scenarios = {s.scenario_id: s for s in pack.scenarios}
    planned = []
    for case in dataset.cases:
        own = [check.as_dict() for check in case.checks]
        if case.scenario is not None:
            if case.scenario not in scenarios:
                raise DatasetError(f"{case.case_id}: unknown scenario {case.scenario!r}")
            own = [check.as_dict() for check in scenarios[case.scenario].checks] + own
        checks = pack.checks_for(case.category, own)
        if not checks:
            raise DatasetError(
                f"{case.case_id}: no checks (category {case.category!r} has no pack defaults)"
            )
        planned.append(PlannedCase(case, tuple(checks)))
    return planned
