"""The accounting-close datasets plan against their rule pack. AI-written."""

from pathlib import Path

import pytest

from app.evaluation.dataset import load_dataset, plan_cases
from app.evaluation.packs import parse_pack

ROOT = Path(__file__).parents[2]
PACK = parse_pack((ROOT / "examples" / "rulepacks" / "accounting-close.yaml").read_bytes())


@pytest.mark.parametrize("name", ["core", "holdout"])
def test_accounting_dataset_plans(name: str) -> None:
    planned = plan_cases(
        load_dataset(ROOT / "datasets" / "accounting-close" / f"{name}.jsonl"), PACK
    )
    assert planned
    for case in planned:
        assert case.case.corpus == "accounting-close"
        rules = {check["rule"] for check in case.checks}
        if case.case.category in ("reconciliation", "flux"):
            assert "tool_called" in rules
            assert "numbers_traceable" in rules


def test_holdout_does_not_repeat_core_questions() -> None:
    core = load_dataset(ROOT / "datasets" / "accounting-close" / "core.jsonl")
    holdout = load_dataset(ROOT / "datasets" / "accounting-close" / "holdout.jsonl")
    assert not {c.question for c in core.cases} & {c.question for c in holdout.cases}
