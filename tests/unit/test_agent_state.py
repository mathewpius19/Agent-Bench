"""AI-provided test cases; learner owns merge_evidence."""

import copy

from app.agents.state import Evidence, merge_evidence


def ev(chunk_id: str, score: float = 0.5) -> Evidence:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc",
        "source": "recon-policy.md",
        "text": f"text {chunk_id}",
        "score": score,
    }


def ids(items: list[Evidence]) -> list[str]:
    return [item["chunk_id"] for item in items]


def test_new_items_are_appended_in_order() -> None:
    assert ids(merge_evidence([ev("a")], [ev("b"), ev("c")])) == ["a", "b", "c"]


def test_items_already_present_are_dropped() -> None:
    merged = merge_evidence([ev("a", 0.9)], [ev("a", 0.1), ev("b")])
    assert ids(merged) == ["a", "b"]
    assert merged[0]["score"] == 0.9  # the existing item wins


def test_duplicates_inside_new_are_dropped() -> None:
    assert ids(merge_evidence([], [ev("a"), ev("b"), ev("a")])) == ["a", "b"]


def test_none_arguments() -> None:
    assert ids(merge_evidence(None, [ev("a")])) == ["a"]
    assert ids(merge_evidence([ev("a")], None)) == ["a"]
    assert merge_evidence(None, None) == []


def test_inputs_are_not_modified() -> None:
    existing, new = [ev("a")], [ev("b")]
    snapshot = copy.deepcopy((existing, new))
    result = merge_evidence(existing, new)
    assert (existing, new) == snapshot
    assert result is not existing
