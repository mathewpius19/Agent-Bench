"""Building a corpus index: header format, document status and passage labels."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.rag.corpus import (
    HEADER_PATTERN,
    CorpusPaths,
    build_index,
    document_files,
    load_chunk_texts,
)
from app.rag.embeddings import EmbeddingSpec


class RecordingEmbedder:
    spec = EmbeddingSpec("fixture", "rev-1", 3, 4096)

    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(self, texts: list[str]) -> Any:
        self.texts += texts
        return np.ones((len(texts), 3), dtype=np.float32)


def build(tmp_path: Path, documents: dict[str, str], **kwargs: int) -> tuple[Any, Any, list[str]]:
    paths = CorpusPaths("demo", tmp_path / "docs", tmp_path / "index")
    paths.docs.mkdir()
    for name, text in documents.items():
        (paths.docs / name).write_text(text, encoding="utf-8")
    embedder = RecordingEmbedder()
    result = build_index(paths, embedder, **kwargs)
    return result, list(load_chunk_texts(paths)[1].values()), embedder.texts


def test_only_active_documents_are_indexed_in_full(tmp_path: Path) -> None:
    body = "filler " * 30
    result, texts, _ = build(
        tmp_path,
        {
            "policy.md": f"# Policy\n\nStatus: active\n\n{body} stale after 60 days",
            "policy-2023.md": f"# Policy (2023)\n\nStatus: superseded by policy\n\n{body} 120 days",
            "policy-draft.md": f"# Policy (DRAFT)\n\nStatus: draft\n\n{body} 45 days",
        },
        size=100,
        overlap=20,
    )
    assert result["not_active"] == ["policy-2023.md", "policy-draft.md"]
    assert result["warnings"] == []
    assert any("60 days" in text for text in texts)
    assert not any("120 days" in text or "45 days" in text for text in texts)


def test_later_passages_carry_title_and_section_but_are_searched_without_them(
    tmp_path: Path,
) -> None:
    text = "# Policy\n\nStatus: active\n\nIntro.\n\n## Stale items\n\n" + "word " * 40
    _, stored, embedded = build(tmp_path, {"policy.md": text}, size=80, overlap=10)
    assert stored[0] == embedded[0] == text[:80]
    assert stored[1] == "[Policy > Stale items]\n" + text[70:150]
    assert embedded[1] == text[70:150]


def test_two_active_versions_are_reported(tmp_path: Path) -> None:
    header = "\n\nStatus: active\n"
    result, _, _ = build(
        tmp_path,
        {
            "policy.md": "# Cash policy" + header,
            "policy-2024.md": "# Cash policy (2024)" + header,
            "retro-10.md": "# Close review: October 2026" + header,
            "retro-11.md": "# Close review: November 2026" + header,
        },
    )
    assert len(result["warnings"]) == 1
    assert "policy-2024.md, policy.md" in result["warnings"][0]


@pytest.mark.parametrize(
    "text,message",
    [("Status: active\n", "must start with"), ("# Old\n\nStatus: draft\n", "no active documents")],
)
def test_unusable_corpora_are_not_published(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build(tmp_path, {"a.md": text})
    assert not (tmp_path / "index").exists()


def test_every_tracked_document_follows_the_header_format() -> None:
    files = [f for docs in Path("data/corpora").glob("*/docs") for f in document_files(docs)]
    assert files
    assert [f.name for f in files if not HEADER_PATTERN.match(f.read_text("utf-8"))] == []
