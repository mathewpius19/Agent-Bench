"""Named corpora: one docs folder and one index per domain. AI-written plumbing.

Layout: <corpora_dir>/<name>/docs/*.md|*.txt and <corpora_dir>/<name>/index/.
Names are slugs, so a request can never point outside the corpora root.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.rag.documents import build_document
from app.rag.embeddings import Embedder
from app.rag.ingestion import chunk_with_metadata
from app.rag.retriever import Retriever

NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
FILENAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.(md|txt)")
MAX_DOCUMENT_BYTES = 5 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 100


@dataclass(frozen=True)
class CorpusPaths:
    name: str
    docs: Path
    index: Path


def corpus_paths(root: str | Path, name: str) -> CorpusPaths:
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise ValueError("corpus name must be a lowercase slug (a-z, 0-9, '-')")
    base = Path(root) / name
    return CorpusPaths(name, base / "docs", base / "index")


def list_corpora(root: str | Path) -> list[dict[str, Any]]:
    root = Path(root)
    if not root.is_dir():
        return []
    corpora = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and NAME_PATTERN.fullmatch(child.name):
            paths = corpus_paths(root, child.name)
            corpora.append(
                {
                    "name": child.name,
                    "documents": len(document_files(paths.docs)) if paths.docs.is_dir() else 0,
                    "indexed": (paths.index / "CURRENT").is_file(),
                }
            )
    return corpora


def document_files(docs_dir: Path) -> list[Path]:
    files = sorted(
        p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(docs_dir.resolve()):
            raise ValueError(f"symlinked documents are not supported: {path.name}")
        if path.stat().st_size > MAX_DOCUMENT_BYTES:
            raise ValueError(f"document exceeds 5 MiB: {path.name}")
    return files


def write_documents(docs_dir: Path, documents: list[tuple[str, str]], replace: bool) -> int:
    """Write uploaded (filename, text) pairs. `replace` removes existing documents first."""
    for filename, text in documents:
        if not FILENAME_PATTERN.fullmatch(filename):
            raise ValueError(f"invalid filename {filename!r}: use a plain name ending .md or .txt")
        if len(text.encode("utf-8")) > MAX_DOCUMENT_BYTES:
            raise ValueError(f"document exceeds 5 MiB: {filename}")
    if len({name for name, _ in documents}) != len(documents):
        raise ValueError("duplicate filenames in upload")
    docs_dir.mkdir(parents=True, exist_ok=True)
    if replace:
        for old in document_files(docs_dir):
            old.unlink()
    for filename, text in documents:
        (docs_dir / filename).write_text(text, encoding="utf-8")
    return len(documents)


def build_index(
    paths: CorpusPaths,
    embedder: Embedder,
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Rebuild the corpus index from its docs folder and publish it atomically."""
    if not paths.docs.is_dir():
        raise FileNotFoundError(f"corpus {paths.name!r} has no docs folder")
    files = document_files(paths.docs)
    if not files:
        raise ValueError(f"corpus {paths.name!r} has no .md or .txt documents")
    chunks = []
    for path in files:
        chunks.extend(chunk_with_metadata(build_document(path), size, overlap))
    manifest = Retriever.build(chunks, embedder).store.save(paths.index)
    return {
        "corpus": paths.name,
        "documents": len(files),
        "chunks": len(chunks),
        "generation": manifest.name.split(".")[0],
    }


def load_chunk_texts(paths: CorpusPaths) -> tuple[str, dict[str, str]]:
    """Current index generation and its chunk_id -> text map, checksum-verified.

    Used by evals to recover the exact passages a run retrieved; traces store
    chunk IDs only. Chunk IDs embed the document hash, so text never drifts.
    """
    generation = (paths.index / "CURRENT").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{32}", generation):
        raise ValueError("invalid index pointer")
    manifest = json.loads((paths.index / f"{generation}.manifest.json").read_text("utf-8"))
    data = (paths.index / f"{generation}.chunks.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.get("chunks_sha256"):
        raise ValueError("chunk metadata checksum mismatch")
    return generation, {str(c["chunk_id"]): str(c["text"]) for c in json.loads(data)}
