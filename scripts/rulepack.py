"""Validate or store a rule pack file (YAML or JSON) without running the server."""

import argparse
import json
import sys
from pathlib import Path

from app.core.config import Settings
from app.evaluation.packs import PackConflict, PackError, PackStore, parse_pack


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "upload", "list"])
    parser.add_argument("file", nargs="?", type=Path)
    args = parser.parse_args()
    store = PackStore(Settings().rulepacks_dir)
    if args.action == "list":
        print(json.dumps(store.list(), indent=2))
        return
    if args.file is None:
        parser.error("a pack file is required")
    try:
        pack = parse_pack(args.file.read_bytes())
        if args.action == "validate":
            print(
                json.dumps(
                    {
                        "valid": True,
                        "pack": f"{pack.pack_id}@{pack.version}",
                        "categories": sorted(pack.category_defaults),
                        "scenarios": len(pack.scenarios),
                    }
                )
            )
        else:
            print(json.dumps({"stored": store.save(pack).ref}))
    except (PackError, PackConflict) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
