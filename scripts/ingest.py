"""Rebuild one corpus index from its docs folder."""

import argparse
import json

from app.core.config import Settings
from app.rag.corpus import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, build_index, corpus_paths
from app.rag.embeddings import SentenceTransformerEmbedder


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=settings.default_corpus)
    parser.add_argument("--size", type=int, default=DEFAULT_CHUNK_SIZE, help="Characters per chunk")
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.size <= 0 or not 0 <= args.overlap < args.size:
        parser.error("Require size > 0 and 0 <= overlap < size")
    try:
        paths = corpus_paths(settings.corpora_dir, args.corpus)
    except ValueError as exc:
        parser.error(str(exc))
    embedder = SentenceTransformerEmbedder(local_files_only=args.local_files_only)
    print(json.dumps(build_index(paths, embedder, args.size, args.overlap)))


if __name__ == "__main__":
    main()
