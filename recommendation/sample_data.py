"""Deterministic synthetic sample dataset in the Amazon-Book text format.

The sample dataset is used **only** for development, automated tests and a
small end-to-end milestone experiment. It is never a substitute for the real
Amazon-Book data: the CLI requires an explicit ``--sample`` flag and the
sample lives in separate directories (``dataset/sample`` and
``dataset/processed/sample``).

Generation model: users and items are assigned to latent preference clusters.
Each user interacts mostly with items of their own cluster plus a few random
cross-cluster items, creating learnable collaborative structure so that
Recall@20 / NDCG@20 are meaningful on the sample too.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parents[1] / "dataset" / "sample"


def _write_interactions(path: Path, rows: Dict[int, List[int]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for user_id in sorted(rows):
            items = rows[user_id]
            line = str(user_id)
            if items:
                line += " " + " ".join(str(item) for item in items)
            handle.write(line + "\n")


def _write_id_list(
    path: Path, n_ids: int, id_prefix: str
) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("org_id remap_id\n")
        for internal_id in range(n_ids):
            handle.write(f"{id_prefix}{internal_id:04d} {internal_id}\n")


def generate_sample_dataset(
    output_dir: Path = DEFAULT_SAMPLE_DIR,
    n_users: int = 300,
    n_items: int = 250,
    n_clusters: int = 5,
    seed: int = 42,
) -> Dict[str, int]:
    """Generate a synthetic sample dataset in Amazon-Book raw format.

    Writes ``train.txt``, ``test.txt``, ``user_list.txt`` and ``item_list.txt``
    to ``output_dir`` and returns summary statistics.
    """
    if n_users < 2 or n_items < 4:
        raise ValueError("Sample dataset needs at least 2 users and 4 items")
    if n_clusters < 1:
        raise ValueError("n_clusters must be >= 1")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    cluster_of_item = [item % n_clusters for item in range(n_items)]
    cluster_items = {
        cluster: [item for item in range(n_items) if cluster_of_item[item] == cluster]
        for cluster in range(n_clusters)
    }

    train: Dict[int, List[int]] = {}
    test: Dict[int, List[int]] = {}

    for user_id in range(n_users):
        cluster = user_id % n_clusters
        preferred_pool = cluster_items[cluster]
        other_pool = [item for item in range(n_items) if cluster_of_item[item] != cluster]

        n_preferred = rng.randint(8, 20)
        n_noise = rng.randint(1, 3)
        interactions = set(rng.sample(preferred_pool, min(n_preferred, len(preferred_pool))))
        interactions.update(rng.sample(other_pool, min(n_noise, len(other_pool))))

        shuffled = sorted(interactions)
        rng.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * 0.15))
        test[user_id] = sorted(shuffled[:n_test])
        train[user_id] = sorted(shuffled[n_test:])  # always non-empty (>= 8 items)

    # Make sure the item vocabulary covers every item in the training split.
    train_items = {item for items in train.values() for item in items}
    test_sets = {user_id: set(items) for user_id, items in test.items()}
    for item in range(n_items):
        if item in train_items:
            continue
        candidates = [
            user_id for user_id in range(n_users) if item not in test_sets[user_id]
        ]
        chosen = rng.choice(candidates)
        train[chosen] = sorted(set(train[chosen]) | {item})

    _write_interactions(output_dir / "train.txt", train)
    _write_interactions(output_dir / "test.txt", test)
    _write_id_list(output_dir / "user_list.txt", n_users, "sample_user_")
    _write_id_list(output_dir / "item_list.txt", n_items, "sample_item_")

    return {
        "users": n_users,
        "items": n_items,
        "train_interactions": sum(len(items) for items in train.values()),
        "test_interactions": sum(len(items) for items in test.values()),
    }
