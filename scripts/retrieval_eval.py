"""Score retrieval against the passage labels in eval datasets. No model calls.

Each case with "evidence" labels is searched exactly as the agent's first search
(the question, at most MAX_QUERY_WORDS words, top_k from settings). A retrieved
chunk is relevant when it contains a labelled quote from the same document
(whitespace-normalized). Per case: recall@k = labels found in the top k / labels;
precision@k = relevant chunks in the top k / k; hit@k = any relevant chunk in the
top k; reciprocal rank of the first relevant chunk. Conversation follow-ups are
skipped: the agent searches their rewritten question, not the text in the file.
Cases tagged "exact-match" (codes, IDs, amounts) are also reported apart from the rest.

  uv run python -m scripts.retrieval_eval datasets/accounting-close/core.jsonl \
      datasets/accounting-close/holdout.jsonl [--out reports/retrieval.json]
"""

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.agents.common import MAX_QUERY_WORDS
from app.api.dependencies import _embedder, _load_retriever, _reranker
from app.core.config import Settings
from app.evaluation.dataset import load_dataset
from app.rag.corpus import corpus_paths, load_chunk_texts


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--corpus", help="default: each case's corpus, else the dataset folder")
    parser.add_argument("--mode", choices=["vector", "hybrid"], default=settings.retrieval_mode)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=settings.rerank)
    parser.add_argument("--out", type=Path, help="write per-case results as JSON")
    args = parser.parse_args()

    top_k = settings.retrieval_top_k
    ks = [k for k in (1, 3, 5, 10) if k <= top_k]
    embedder = _embedder(settings.embedding_local_files_only)
    reranker = _reranker(settings.embedding_local_files_only) if args.rerank else None
    norm: Callable[[str], str] = lambda text: re.sub(r"\s+", " ", text).strip().lower()  # noqa: E731

    rows: list[dict[str, Any]] = []
    generations: dict[str, str] = {}
    sizes: dict[str, dict[str, int]] = {}
    datasets: dict[str, str] = {}
    for path in args.datasets:
        dataset = load_dataset(path)
        datasets[str(path)] = dataset.sha256
        for case in dataset.cases:
            if not case.evidence or case.conversation:
                continue
            corpus = args.corpus or case.corpus or path.parent.name
            paths = corpus_paths(settings.corpora_dir, corpus)
            if corpus not in generations:
                generations[corpus] = (paths.index / "CURRENT").read_text("utf-8").strip()
                chunks = load_chunk_texts(paths)[1]
                sizes[corpus] = {
                    "documents_indexed": len({chunk_id.split(":")[0] for chunk_id in chunks}),
                    "passages": len(chunks),
                }
            retriever = _load_retriever(
                str(paths.index), generations[corpus], embedder, args.mode, reranker
            )
            query = " ".join(case.question.split()[:MAX_QUERY_WORDS])
            hits = retriever.search(query, top_k)
            # For each retrieved chunk, the indexes of the labels it contains.
            found = [
                {
                    i
                    for i, label in enumerate(case.evidence)
                    if Path(str(hit["source"])).name == label.source
                    and norm(label.quote) in norm(str(hit["text"]))
                }
                for hit in hits
            ]
            first = next((rank for rank, labels in enumerate(found, 1) if labels), None)
            rows.append(
                {
                    "case_id": case.case_id,
                    "category": case.category or "uncategorized",
                    "exact_match": "exact-match" in case.tags,
                    "labels": len(case.evidence),
                    "first_relevant_rank": first,
                    "retrieved": [Path(str(h["source"])).name for h in hits],
                    **{
                        f"recall@{k}": len(set().union(*found[:k])) / len(case.evidence) for k in ks
                    },
                    **{f"precision@{k}": sum(bool(f) for f in found[:k]) / k for k in ks},
                    **{f"hit@{k}": int(first is not None and first <= k) for k in ks},
                    "rr": 1 / first if first else 0.0,
                }
            )
    if not rows:
        parser.error("no cases with evidence labels")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups["exact-match" if row["exact_match"] else "ordinary"].append(row)
        groups[row["category"]].append(row)
    metrics = [f"{m}@{k}" for m in ("hit", "recall", "precision") for k in ks] + ["rr"]
    print(f"mode={args.mode} rerank={args.rerank} top_k={top_k} index={generations} size={sizes}")
    print("| group | n | " + " | ".join(m.replace("rr", "MRR") for m in metrics) + " |")
    print("|---|---|" + "---|" * len(metrics))
    order = {"all": 0, "exact-match": 1, "ordinary": 2}
    for name, group in sorted(groups.items(), key=lambda item: (order.get(item[0], 3), item[0])):
        means = [sum(r[m] for r in group) / len(group) for m in metrics]
        print(f"| {name} | {len(group)} | " + " | ".join(f"{v:.1%}" for v in means) + " |")
    misses = [r for r in rows if r["first_relevant_rank"] != 1]
    if misses:
        print("\nNot ranked first:")
        for r in misses:
            print(
                f"  {r['case_id']} [{r['category']}] rank {r['first_relevant_rank']}: "
                f"{', '.join(r['retrieved'])}"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "retrieval_mode": args.mode,
            "rerank": args.rerank,
            "top_k": top_k,
            "index_generation": generations,
            "index_size": sizes,
            "datasets": datasets,
            "cases": rows,
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
