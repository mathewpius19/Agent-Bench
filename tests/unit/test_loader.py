"""Regression tests for loader."""

from pathlib import Path

import pytest

from app.rag.loader import load_document


@pytest.mark.parametrize(
    "filename,content",
    [
        ("notes.txt", "Retries: 3"),
        ("guide.md", "# Guide\nHello\n"),
        ("empty.txt", ""),
        ("spaces.txt", "  hello\n"),
        ("NOTES.TXT", "Uppercase extension"),
        ("GUIDE.MD", "# Uppercase markdown"),
        ("unicode.txt", "Café — 你好 👋\n"),
        ("punctuation.txt", ";;"),
    ],
)
def test_load_document_preserves_text(tmp_path: Path, filename: str, content: str) -> None:
    path = tmp_path / filename
    path.write_text(content, encoding="utf-8")

    result = load_document(path)

    assert isinstance(result, str)
    assert result == content


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.txt")


def test_directory(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        load_document(tmp_path)


@pytest.mark.parametrize("filename", ["photo.png", "script.py", "no_extension"])
def test_unsupported_extension(tmp_path: Path, filename: str) -> None:
    path = tmp_path / filename
    path.write_text("Example content", encoding="utf-8")

    with pytest.raises(ValueError):
        load_document(path)


def test_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(UnicodeDecodeError):
        load_document(path)


def test_missing_file_checked_before_extension(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "missing.png")


def test_directory_with_supported_extension(tmp_path: Path) -> None:
    path = tmp_path / "folder.txt"
    path.mkdir()

    with pytest.raises(IsADirectoryError):
        load_document(path)
