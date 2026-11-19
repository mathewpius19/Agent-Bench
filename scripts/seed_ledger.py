"""Build the deterministic demo ledger (SQLite) used by the accounting tools."""

import argparse
from pathlib import Path

from app.core.config import Settings
from app.tools.ledger_seed import build_ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(Settings().ledger_db))
    args = parser.parse_args()
    print(build_ledger(args.out))


if __name__ == "__main__":
    main()
