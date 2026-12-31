"""Search one corpus index and print scored evidence as JSON."""

import argparse
import json

from app.core.config import Settings
from app.rag.corpus import corpus_paths
from app.rag.embeddings import SentenceTransformerEmbedder
from app.rag.index import FaissStore
from app.rag.reranker import CrossEncoderReranker
from app.rag.retriever import Retriever


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--corpus", default=settings.default_corpus)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, help="vector mode only")
    parser.add_argument("--mode", choices=["vector", "hybrid"], default=settings.retrieval_mode)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=settings.rerank)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    paths = corpus_paths(settings.corpora_dir, args.corpus)
    embedder = SentenceTransformerEmbedder(local_files_only=args.local_files_only)
    store = FaissStore.load(paths.index, embedder.spec)
    reranker = CrossEncoderReranker(local_files_only=args.local_files_only) if args.rerank else None
    result = Retriever(store, embedder, reranker, args.mode).search(
        args.query, args.top_k, args.min_score
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
