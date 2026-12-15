#!/usr/bin/env python
"""Create the small synthetic sample dataset used for development and tests.

The same generator lives in ``recommendation.sample_data`` so tests can
import it; this script is a thin CLI wrapper.

Usage:
    python scripts/generate_sample_dataset.py
    python scripts/generate_sample_dataset.py --output-dir dataset/sample --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the project root importable when the script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recommendation.sample_data import DEFAULT_SAMPLE_DIR, generate_sample_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_SAMPLE_DIR))
    parser.add_argument("--users", type=int, default=300)
    parser.add_argument("--items", type=int, default=250)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = generate_sample_dataset(
        output_dir=Path(args.output_dir),
        n_users=args.users,
        n_items=args.items,
        n_clusters=args.clusters,
        seed=args.seed,
    )
    print("Synthetic sample dataset created (NOT the real Amazon-Book data):")
    print(f"  directory          : {args.output_dir}")
    print(f"  users              : {stats['users']:,}")
    print(f"  items              : {stats['items']:,}")
    print(f"  train interactions : {stats['train_interactions']:,}")
    print(f"  test interactions  : {stats['test_interactions']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
