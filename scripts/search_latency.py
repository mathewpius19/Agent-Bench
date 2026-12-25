"""Measure search latency on synthetic corpora. No model calls, no embedding time.

Vectors are random and passages are random words, so this measures speed only, never
search quality. Each size is searched one at a time, then by 8 callers at once.

  uv run --extra rag python -m scripts.search_latency [--sizes 283 5000 20000] [--out FILE]
"""

import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from app.rag.embeddings import EmbeddingSpec
from app.rag.index import FaissStore

DIMENSION = 384
CALLERS = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[283, 5000, 20000])
    parser.add_argument("--searches", type=int, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    # A few words are common and most are rare, as in real text.
    words = np.array([f"word{i}" for i in range(5000)])
    weights = 1 / np.arange(1, len(words) + 1)
    weights /= weights.sum()
    rows: list[dict[str, Any]] = []
    for size in args.sizes:
        chunks: list[dict[str, str | int]] = [
            {
                "chunk_id": f"c{i:06}",
                "document_id": "d",
                "source": "synthetic.md",
                "content_sha256": "synthetic",
                "chunk_index": i,
                "text": " ".join(rng.choice(words, 90, p=weights)),
            }
            for i in range(size)
        ]
        started = time.perf_counter()
        spec = EmbeddingSpec("synthetic", "1", DIMENSION, 256)
        store = FaissStore(chunks, rng.normal(size=(size, DIMENSION)), spec)
        build_seconds = time.perf_counter() - started
        queries = [
            (" ".join(rng.choice(words, 12, p=weights)), rng.normal(size=(1, DIMENSION)))
            for _ in range(args.searches)
        ]

        def timed(mode: str, query: tuple[str, Any], store: FaissStore = store) -> float:
            begin = time.perf_counter()
            if mode == "hybrid":
                store.hybrid_search(query[0], query[1], 20)
            else:
                store.search(query[1], 5)
            return (time.perf_counter() - begin) * 1000

        for mode in ("vector", "hybrid"):
            timed(mode, queries[0])  # start-up is not part of a search
            alone = [timed(mode, q) for q in queries]
            with ThreadPoolExecutor(CALLERS) as pool:
                together = list(pool.map(lambda q, mode=mode: timed(mode, q), queries))
            for callers, times in ((1, alone), (CALLERS, together)):
                p50, p95 = (round(float(np.percentile(times, p)), 2) for p in (50, 95))
                rows.append(
                    {
                        "passages": size,
                        "mode": mode,
                        "callers": callers,
                        "p50_ms": p50,
                        "p95_ms": p95,
                        "build_seconds": round(build_seconds, 2),
                    }
                )
                print(json.dumps(rows[-1]), flush=True)
    if args.out:
        report = {"machine": platform.platform(), "searches": args.searches, "results": rows}
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
