"""Run an eval dataset against the agent and write results.jsonl + manifest.json.

Example:
  uv run --extra rag python -m scripts.run_evals \\
      --dataset datasets/engineering-docs/core.jsonl \\
      --pack examples/rulepacks/engineering-docs.yaml --repeats 3
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.core.config import Settings
from app.evaluation.dataset import DatasetError, load_dataset, plan_cases
from app.evaluation.local_agent import AGENTS
from app.evaluation.packs import PackConflict, PackError, PackStore, StoredPack, parse_pack
from app.evaluation.reporting import render_run
from app.evaluation.runner import RunConfig, load_results, run_suite
from app.rag.corpus import corpus_paths, load_chunk_texts


def resolve_pack(store: PackStore, value: str) -> StoredPack:
    """A file path is validated and stored (idempotent); otherwise 'id' or 'id@version'."""
    path = Path(value)
    if path.is_file():
        return store.save(parse_pack(path.read_bytes()))
    pack_id, _, version = value.partition("@")
    return store.get(pack_id, int(version) if version else None)


def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pack", required=True, help="pack file, pack id, or id@version")
    parser.add_argument("--corpus", default=settings.default_corpus)
    parser.add_argument("--agent", choices=sorted(AGENTS), default="baseline")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--evidence", choices=["retrieved", "cited"], default="retrieved")
    parser.add_argument("--out", type=Path, default=Path("reports/evals"))
    args = parser.parse_args()

    try:
        stored = resolve_pack(PackStore(settings.rulepacks_dir), args.pack)
        dataset = load_dataset(args.dataset)
        planned = plan_cases(dataset, stored.pack)
        generation, chunk_texts = load_chunk_texts(corpus_paths(settings.corpora_dir, args.corpus))
        agent = AGENTS[args.agent](settings)
    except (PackError, PackConflict, DatasetError, FileNotFoundError, ValueError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        raise SystemExit(2) from exc

    config = RunConfig(
        corpus=args.corpus,
        corpus_generation=generation,
        chunk_texts=chunk_texts,
        pack_ref=stored.ref,
        repeats=args.repeats,
        concurrency=args.concurrency,
        evidence=args.evidence,
    )
    total = len(planned) * args.repeats
    print(
        f"running {len(planned)} cases x {args.repeats} = {total} tasks "
        f"with {agent.description['model']}",
        file=sys.stderr,
    )
    output = asyncio.run(run_suite(planned, dataset, agent, config, args.out))
    report = output.directory / "report.md"
    report.write_text(render_run(*load_results(output.directory)), encoding="utf-8")
    print(
        json.dumps(
            {
                "run_id": output.run_id,
                "directory": str(output.directory),
                "records": output.records,
                "runner_errors": output.runner_errors,
                "report": str(report),
            }
        )
    )


if __name__ == "__main__":
    main()
