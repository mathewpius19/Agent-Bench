"""Search a trusted local snapshot and print scored evidence as JSON."""

import argparse
import json
from pathlib import Path

from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.index import FaissStore
from app.rag.retriever import Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--index", type=Path, default=Path("data/index"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    embedder = SentenceTransformerEmbedder(local_files_only=args.local_files_only)
    store = FaissStore.load(args.index, embedder.spec)
    result = Retriever(store, embedder).search(args.query, args.top_k, args.min_score)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
