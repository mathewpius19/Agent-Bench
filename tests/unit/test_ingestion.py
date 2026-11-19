"""Regression tests for ingestion."""

from copy import deepcopy

import pytest

from app.rag.ingestion import chunk_with_metadata


@pytest.fixture
def document():
    return {
        "document_id": "doc123",
        "source": "/docs/example.txt",
        "content_sha256": "rev456",
        "text": "abcdefghij",
    }


def test_exact_chunk_records(document):
    assert chunk_with_metadata(document, 4, 1) == [
        {
            "document_id": "doc123",
            "source": "/docs/example.txt",
            "content_sha256": "rev456",
            "chunk_id": "doc123:rev456:chars-v1:4:1:0",
            "chunk_index": 0,
            "text": "abcd",
        },
        {
            "document_id": "doc123",
            "source": "/docs/example.txt",
            "content_sha256": "rev456",
            "chunk_id": "doc123:rev456:chars-v1:4:1:1",
            "chunk_index": 1,
            "text": "defg",
        },
        {
            "document_id": "doc123",
            "source": "/docs/example.txt",
            "content_sha256": "rev456",
            "chunk_id": "doc123:rev456:chars-v1:4:1:2",
            "chunk_index": 2,
            "text": "ghij",
        },
    ]


@pytest.mark.parametrize(
    "text,size,overlap,expected",
    [
        ("", 4, 1, []),
        ("abc", 10, 2, ["abc"]),
        ("abcd", 4, 1, ["abcd"]),
        ("abcde", 2, 0, ["ab", "cd", "e"]),
        ("a\nb!", 2, 0, ["a\n", "b!"]),
        ("é你好", 2, 1, ["é你", "你好"]),
    ],
)
def test_chunk_text_and_order(document, text, size, overlap, expected):
    result = chunk_with_metadata({**document, "text": text}, size, overlap)
    assert isinstance(result, list)
    assert [record["text"] for record in result] == expected
    assert [record["chunk_index"] for record in result] == list(range(len(expected)))
    assert len({record["chunk_id"] for record in result}) == len(result)


def test_repeated_calls_are_deterministic(document):
    assert chunk_with_metadata(document, 4, 1) == chunk_with_metadata(document, 4, 1)


def test_input_is_not_modified(document):
    original = deepcopy(document)
    chunk_with_metadata(document, 4, 1)
    assert document == original


def test_records_and_calls_are_independent(document):
    first = chunk_with_metadata(document, 4, 1)
    second = chunk_with_metadata(document, 4, 1)
    first[0]["source"] = "changed"
    assert first[1]["source"] == document["source"]
    assert second[0]["source"] == document["source"]
    assert document["source"] == "/docs/example.txt"


@pytest.mark.parametrize("field,value", [("document_id", "doc999"), ("content_sha256", "rev999")])
def test_identity_or_revision_changes_chunk_ids(document, field, value):
    original = chunk_with_metadata(document, 4, 1)
    changed = chunk_with_metadata({**document, field: value}, 4, 1)
    assert {item["chunk_id"] for item in original}.isdisjoint(item["chunk_id"] for item in changed)
    assert all(item[field] == value for item in changed)


@pytest.mark.parametrize("size,overlap", [(5, 1), (4, 0)])
def test_settings_change_chunk_ids(document, size, overlap):
    original = chunk_with_metadata(document, 4, 1)
    changed = chunk_with_metadata(document, size, overlap)
    assert {item["chunk_id"] for item in original}.isdisjoint(item["chunk_id"] for item in changed)


@pytest.mark.parametrize("missing", ["document_id", "source", "content_sha256", "text"])
@pytest.mark.parametrize("text", ["abcdefghij", ""])
def test_missing_field_raises_even_for_empty_text(document, missing, text):
    incomplete = {**document, "text": text}
    del incomplete[missing]
    with pytest.raises(KeyError):
        chunk_with_metadata(incomplete, 4, 1)


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (4, -1), (4, 4), (4, 5)])
@pytest.mark.parametrize("text", ["abcdefghij", ""])
def test_invalid_chunk_settings_propagate(document, text, size, overlap):
    with pytest.raises(ValueError):
        chunk_with_metadata({**document, "text": text}, size, overlap)
