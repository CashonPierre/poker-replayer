"""
CLI to index a directory of .phh files into data/corpus_index.duckdb.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Running this file directly puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.phh_indexer import index_phh_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Index .phh files into DuckDB.")
    parser.add_argument(
        "--phh-dir",
        type=Path,
        default=Path("data/raw/pluribus"),
        help="Directory containing .phh hand files.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("data/corpus_index.duckdb"),
        help="Target DuckDB path for corpus index.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate corpus_index.duckdb before indexing.",
    )
    args = parser.parse_args()

    if not args.phh_dir.exists():
        raise SystemExit(f"PHH directory does not exist: {args.phh_dir}")

    count = index_phh_directory(args.phh_dir, db_path=args.db_path, rebuild=args.rebuild)
    print(f"Indexed {count} .phh hands into {args.db_path}")


if __name__ == "__main__":
    main()
