"""Regression tests for documents."""

import hashlib
from pathlib import Path

import pytest

from app.rag.documents import build_document


def test_document_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "example.txt"
    path.write_text("abc", encoding="utf-8")
    source = str(path.resolve())

    assert build_document(path) == {
        "document_id": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "source": source,
        "content_sha256": ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        "text": "abc",
    }


def test_unchanged_file_returns_identical_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# Notes\nRetries: 3\n", encoding="utf-8")

    assert build_document(path) == build_document(path)


def test_edit_changes_content_hash_but_preserves_identity(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("abc", encoding="utf-8")
    before = build_document(path)
    path.write_text("abcd", encoding="utf-8")
    after = build_document(path)

    assert before["document_id"] == after["document_id"]
    assert before["source"] == after["source"]
    assert before["content_sha256"] != after["content_sha256"]
    assert before["text"] == "abc"
    assert after["text"] == "abcd"


def test_identical_text_at_different_paths(tmp_path: Path) -> None:
    first_path = tmp_path / "first.txt"
    second_path = tmp_path / "second.txt"
    first_path.write_text("Same text", encoding="utf-8")
    second_path.write_text("Same text", encoding="utf-8")
    first = build_document(first_path)
    second = build_document(second_path)

    assert first["document_id"] != second["document_id"]
    assert first["source"] != second["source"]
    assert first["content_sha256"] == second["content_sha256"]
    assert first["text"] == second["text"]


def test_relative_and_absolute_paths_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("Hello", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert build_document(Path("notes.txt")) == build_document(path.resolve())


def test_empty_document(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")
    result = build_document(path)

    assert result["text"] == ""
    assert result["content_sha256"] == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )


def test_unicode_and_whitespace_preserved(tmp_path: Path) -> None:
    path = tmp_path / "unicode.md"
    text = "  Café — 你好 👋\n\n"
    path.write_text(text, encoding="utf-8")
    result = build_document(path)

    assert result["text"] == text
    assert result["content_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_missing_file_error_propagates(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_document(tmp_path / "missing.txt")


def test_unsupported_file_error_propagates(tmp_path: Path) -> None:
    path = tmp_path / "script.py"
    path.write_text("Example", encoding="utf-8")

    with pytest.raises(ValueError):
        build_document(path)


def test_directory_error_propagates(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        build_document(tmp_path)


def test_invalid_utf8_error_propagates(tmp_path: Path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(UnicodeDecodeError):
        build_document(path)
