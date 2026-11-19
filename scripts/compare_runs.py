"""Compare two eval runs on the same dataset and write a Markdown comparison."""

import argparse
from pathlib import Path

from app.evaluation.reporting import render_comparison
from app.evaluation.runner import load_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path, help="run directory, e.g. reports/evals/eval_...")
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--out", type=Path, help="write here instead of printing")
    args = parser.parse_args()
    text = render_comparison(load_results(args.run_a), load_results(args.run_b))
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(args.out)
    else:
        print(text)


if __name__ == "__main__":
    main()
