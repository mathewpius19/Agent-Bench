"""Regression tests for chunker."""

import pytest

from app.rag.chunker import chunk_document


@pytest.mark.parametrize(
    "text,size,overlap,expected",
    [
        ("", 4, 1, []),
        ("a", 4, 0, ["a"]),
        ("hello", 10, 2, ["hello"]),
        ("hello", 5, 2, ["hello"]),
        ("abcdefghij", 4, 0, ["abcd", "efgh", "ij"]),
        ("abcdefghij", 4, 1, ["abcd", "defg", "ghij"]),
        ("abcde", 2, 0, ["ab", "cd", "e"]),
        ("abcdef", 3, 2, ["abc", "bcd", "cde", "def"]),
        ("abcd", 2, 1, ["ab", "bc", "cd"]),
        ("abc", 1, 0, ["a", "b", "c"]),
        ("hi there", 3, 0, ["hi ", "the", "re"]),
        ("a\nb!", 2, 0, ["a\n", "b!"]),
    ],
)
def test_chunk_document(text, size, overlap, expected):
    assert chunk_document(text, size, overlap) == expected


@pytest.mark.parametrize(
    "text,size,overlap",
    [
        ("abcdef", 0, 0),
        ("abcdef", -1, 0),
        ("abcdef", 3, -1),
        ("abcdef", 3, 3),
        ("abcdef", 3, 4),
        ("", 0, 0),
    ],
)
def test_invalid_values(text, size, overlap):
    with pytest.raises(ValueError):
        chunk_document(text, size, overlap)


@pytest.mark.parametrize(
    "text,size,overlap",
    [
        (None, 4, 1),
        (123, 4, 1),
        (["hello"], 4, 1),
        ("hello", 2.5, 1),
        ("hello", 4, "1"),
        ("hello", True, 0),
        ("hello", 4, False),
    ],
)
def test_invalid_types(text, size, overlap):
    with pytest.raises(TypeError):
        chunk_document(text, size, overlap)
