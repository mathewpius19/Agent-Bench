"""Build a complete local corpus snapshot."""

import argparse
import json
from pathlib import Path

from app.rag.documents import build_document
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.ingestion import chunk_with_metadata
from app.rag.retriever import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/docs"))
    parser.add_argument("--index", type=Path, default=Path("data/index"))
    parser.add_argument(
        "--size", type=int, default=600, help="Characters; tokenizer checks model limit"
    )
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if not args.source.is_dir():
        parser.error("--source must be a trusted local directory")
    if args.size <= 0 or not 0 <= args.overlap < args.size:
        parser.error("Require size > 0 and 0 <= overlap < size")
    files = sorted(
        p for p in args.source.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not files:
        parser.error("No Markdown/text documents found")
    chunks = []
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(args.source.resolve()):
            parser.error("Symlinked documents outside the source corpus are not supported")
        if path.stat().st_size > 5 * 1024 * 1024:
            parser.error(f"Document exceeds the 5 MiB local ingestion limit: {path.name}")
        chunks.extend(chunk_with_metadata(build_document(path), args.size, args.overlap))
    embedder = SentenceTransformerEmbedder(local_files_only=args.local_files_only)
    retriever = Retriever.build(chunks, embedder)
    manifest = retriever.store.save(args.index)
    print(json.dumps({"documents": len(files), "chunks": len(chunks), "manifest": str(manifest)}))


if __name__ == "__main__":
    main()
