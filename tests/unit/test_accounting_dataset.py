"""The accounting-close datasets plan against their rule pack. AI-written."""

import re
from pathlib import Path

import pytest

from app.evaluation.dataset import load_dataset, plan_cases
from app.evaluation.packs import parse_pack
from app.rag.chunker import chunk_document
from app.rag.corpus import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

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


@pytest.mark.parametrize("path", sorted((ROOT / "datasets").glob("*/*.jsonl")), ids=str)
def test_evidence_quotes_lie_whole_in_one_chunk(path: Path) -> None:
    """A label is only scoreable if its quote is in one chunk of its document.
    Fails when a document edit removes or splits a labelled passage."""
    norm = lambda text: re.sub(r"\s+", " ", text).strip().lower()  # noqa: E731
    for case in load_dataset(path).cases:
        corpus = case.corpus or path.parent.name
        for label in case.evidence:
            doc = ROOT / "data" / "corpora" / corpus / "docs" / label.source
            assert doc.is_file(), f"{case.case_id}: no document {label.source}"
            text = doc.read_text("utf-8")
            chunks = chunk_document(text, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP)
            assert any(norm(label.quote) in norm(c) for c in chunks), (
                f"{case.case_id}: quote not in one chunk of {label.source}: {label.quote!r}"
            )


def test_holdout_does_not_repeat_core_questions() -> None:
    core = load_dataset(ROOT / "datasets" / "accounting-close" / "core.jsonl")
    holdout = load_dataset(ROOT / "datasets" / "accounting-close" / "holdout.jsonl")
    assert not {c.question for c in core.cases} & {c.question for c in holdout.cases}
