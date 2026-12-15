"""Data preprocessing for the Amazon-Book LightGCN pipeline.

Pipeline (``preprocess_dataset``):

1. Load the raw Amazon-Book files (``train.txt``, ``test.txt``, optional
   ``user_list.txt`` / ``item_list.txt``) through :mod:`recommendation.data_loader`.
2. Remove duplicate user-item interactions (already done by the parser,
   re-applied defensively).
3. Optionally apply configurable k-core style filtering
   (``min_user_interactions`` / ``min_item_interactions``).
4. Create continuous internal ids ``0 .. N-1`` for users and items, keeping a
   mapping back to the original (Amazon) ids.
5. Split the raw training interactions into train / validation **per user**
   with a fixed seed. The raw ``test.txt`` file is kept as the held-out test
   split (validation interactions never leak into training).
6. Save processed files (``train.txt``, ``valid.txt``, ``test.txt``,
   ``user_mapping.tsv``, ``item_mapping.tsv``, ``metadata.json``) and print
   statistics.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from . import data_loader
from .data_loader import (
    ITEM_MAPPING_FILE,
    METADATA_FILE,
    TEST_FILE,
    TRAIN_FILE,
    USER_MAPPING_FILE,
    VALID_FILE,
)


# ---------------------------------------------------------------------------
# Cleaning / filtering
# ---------------------------------------------------------------------------
def deduplicate_interactions(
    interactions: Mapping[int, Iterable[int]],
) -> Tuple[Dict[int, List[int]], int]:
    """Remove duplicate ``(user, item)`` pairs, preserving first-seen order.

    Returns:
        ``(clean_interactions, removed_count)``. Users with an empty item list
        are dropped.
    """
    clean: Dict[int, List[int]] = {}
    removed = 0
    for user_id in sorted(interactions):
        seen = set()
        kept: List[int] = []
        for item_id in interactions[user_id]:
            if item_id in seen:
                removed += 1
                continue
            seen.add(item_id)
            kept.append(item_id)
        if kept:
            clean[user_id] = kept
    return clean, removed


def filter_interactions(
    interactions: Mapping[int, Iterable[int]],
    min_user_interactions: int = 1,
    min_item_interactions: int = 1,
) -> Tuple[Dict[int, List[int]], Dict[str, int]]:
    """Iteratively remove users/items with too few interactions (k-core style).

    Filtering is repeated until no user or item violates the thresholds, so
    the result is deterministic and independent of dictionary order.

    Args:
        interactions: ``user_id -> item_ids`` mapping.
        min_user_interactions: Minimum number of interactions for a user.
        min_item_interactions: Minimum number of interactions for an item.

    Returns:
        ``(filtered_interactions, stats)``.
    """
    if min_user_interactions < 1 or min_item_interactions < 1:
        raise ValueError("Interaction thresholds must be >= 1")

    filtered: Dict[int, List[int]] = {
        int(user_id): list(items) for user_id, items in interactions.items() if items
    }
    stats = {"removed_users": 0, "removed_items": 0, "removed_interactions": 0}

    while True:
        changed = False

        item_degree = Counter()
        for items in filtered.values():
            item_degree.update(items)
        drop_items = {
            item_id
            for item_id, degree in item_degree.items()
            if degree < min_item_interactions
        }
        if drop_items:
            changed = True
            for user_id in filtered:
                before = len(filtered[user_id])
                kept = [item for item in filtered[user_id] if item not in drop_items]
                if len(kept) != before:
                    stats["removed_interactions"] += before - len(kept)
                    filtered[user_id] = kept
            stats["removed_items"] += len(drop_items)

        drop_users = [
            user_id
            for user_id, items in filtered.items()
            if len(items) < min_user_interactions
        ]
        if drop_users:
            changed = True
            for user_id in drop_users:
                stats["removed_interactions"] += len(filtered[user_id])
                del filtered[user_id]
            stats["removed_users"] += len(drop_users)

        if not changed:
            break

    return filtered, stats


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def split_train_validation(
    train_interactions: Mapping[int, Iterable[int]],
    validation_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    """Split training interactions into train and validation sets per user.

    Strategy (documented for the thesis):
      * Users are processed in ascending id order with one ``random.Random(seed)``
        instance, making the split fully reproducible across runs.
      * Each user's interaction list is shuffled. ``max(1, int(n * ratio))``
        interactions (capped at ``n - 1``) form the validation set, the rest
        stays in training.
      * Users with a single interaction keep it in training and receive an
        empty validation list (so every user has at least one training item).

    Returns:
        ``(new_train, validation)``; both contain every user of the input and
        the two sets are disjoint.
    """
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be in (0, 1)")

    rng = random.Random(seed)
    new_train: Dict[int, List[int]] = {}
    validation: Dict[int, List[int]] = {}

    for user_id in sorted(train_interactions):
        items = list(train_interactions[user_id])
        rng.shuffle(items)

        if len(items) <= 1:
            new_train[user_id] = items
            validation[user_id] = []
            continue

        n_valid = min(max(1, int(len(items) * validation_ratio)), len(items) - 1)
        validation[user_id] = items[:n_valid]
        new_train[user_id] = items[n_valid:]

    return new_train, validation


# ---------------------------------------------------------------------------
# ID mapping
# ---------------------------------------------------------------------------
def create_id_mappings(
    raw_ids: Iterable[int],
    org_ids: Optional[Mapping[int, str]] = None,
) -> Tuple[Dict[int, int], Dict[int, str]]:
    """Create continuous internal ids ``0 .. N-1`` for a set of raw ids.

    Args:
        raw_ids: Raw dataset ids that must be mapped.
        org_ids: Optional ``raw_id -> original_id`` mapping (from
            ``user_list.txt`` / ``item_list.txt``). Missing entries fall back
            to the string form of the raw id.

    Returns:
        ``(raw_to_internal, internal_to_original)`` mappings.
    """
    raw_to_internal: Dict[int, int] = {}
    internal_to_original: Dict[int, str] = {}
    for internal_id, raw_id in enumerate(sorted(set(int(i) for i in raw_ids))):
        raw_to_internal[raw_id] = internal_id
        if org_ids is not None and raw_id in org_ids:
            internal_to_original[internal_id] = str(org_ids[raw_id])
        else:
            internal_to_original[internal_id] = str(raw_id)
    return raw_to_internal, internal_to_original


# ---------------------------------------------------------------------------
# Writing processed files
# ---------------------------------------------------------------------------
def save_interactions(path: Path, interactions: Mapping[int, Iterable[int]]) -> None:
    """Write interactions in the LightGCN text format (sorted by user id)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for user_id in sorted(interactions):
            items = list(interactions[user_id])
            line = str(user_id)
            if items:
                line += " " + " ".join(str(item) for item in items)
            handle.write(line + "\n")


def save_mapping(path: Path, mapping: Mapping[int, str]) -> None:
    """Write an ``internal_id -> original_id`` mapping as a TSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("internal_id\toriginal_id\n")
        for internal_id in sorted(mapping):
            handle.write(f"{internal_id}\t{mapping[internal_id]}\n")


# ---------------------------------------------------------------------------
# End-to-end preprocessing
# ---------------------------------------------------------------------------
def _pairs(interactions: Mapping[int, Iterable[int]]) -> set:
    return {(user, item) for user, items in interactions.items() for item in items}


def verify_splits(
    train: Mapping[int, Iterable[int]],
    valid: Mapping[int, Iterable[int]],
    test: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
) -> None:
    """Raise ``AssertionError`` if processed splits violate integrity rules."""
    train_pairs, valid_pairs, test_pairs = _pairs(train), _pairs(valid), _pairs(test)

    if train_pairs & valid_pairs:
        raise AssertionError("Leakage: train and validation interactions overlap")
    if (train_pairs | valid_pairs) & test_pairs:
        raise AssertionError("Leakage: test interactions overlap train/validation")

    for name, split in (("train", train), ("valid", valid), ("test", test)):
        pairs = _pairs(split)
        total = sum(len(items) for items in split.values())
        if total != len(pairs):
            raise AssertionError(f"Duplicate interactions detected in {name}")
        for user, items in split.items():
            if not 0 <= user < num_users:
                raise AssertionError(f"User id {user} out of range in {name}")
            if any(not 0 <= item < num_items for item in items):
                raise AssertionError(f"Item id out of range in {name}")


def preprocess_dataset(
    raw_dir: Path,
    processed_dir: Path,
    *,
    validation_ratio: float = 0.10,
    min_user_interactions: int = 1,
    min_item_interactions: int = 1,
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Run the full cleaning/mapping/splitting pipeline and save the result.

    Args:
        raw_dir: Directory with the raw Amazon-Book files.
        processed_dir: Output directory for processed files and metadata.
        validation_ratio: Fraction of each user's training interactions used
            for validation.
        min_user_interactions: Minimum training interactions per user.
        min_item_interactions: Minimum training interactions per item.
        seed: Random seed for the validation split.
        verbose: Print a statistics report.

    Returns:
        Dictionary with statistics about the preprocessing run.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    # 1-2. Load raw files and remove duplicate interactions. The loader already
    # removes duplicate (user, item) pairs while parsing and reports them in
    # its stats; deduplicate_interactions additionally drops users that ended
    # up with an empty item list.
    raw = data_loader.load_raw_dataset(raw_dir)
    raw_train, train_dups = deduplicate_interactions(raw.train.interactions)
    raw_test, test_dups = deduplicate_interactions(raw.test.interactions)
    duplicates_removed = (
        raw.train.stats.get("duplicate_pairs_removed", 0)
        + raw.test.stats.get("duplicate_pairs_removed", 0)
        + train_dups
        + test_dups
    )

    # 3. Configurable k-core style filtering of the training interactions.
    filtered_train, filter_stats = filter_interactions(
        raw_train,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
    )
    kept_users = set(filtered_train)
    kept_items = {item for items in filtered_train.values() for item in items}

    # Restrict the test split to the filtered user/item vocabulary.
    test_filtered: Dict[int, List[int]] = {}
    test_dropped = 0
    for user_id, items in raw_test.items():
        if user_id not in kept_users:
            test_dropped += len(items)
            continue
        kept = [item for item in items if item in kept_items]
        test_dropped += len(items) - len(kept)
        if kept:
            test_filtered[user_id] = kept

    # 4. Continuous internal ids + mappings back to original ids.
    user_raw_to_internal, user_internal_to_original = create_id_mappings(
        kept_users, raw.user_org_ids
    )
    item_raw_to_internal, item_internal_to_original = create_id_mappings(
        kept_items, raw.item_org_ids
    )
    num_users = len(user_internal_to_original)
    num_items = len(item_internal_to_original)

    mapped_train = {
        user_raw_to_internal[user_id]: [item_raw_to_internal[item] for item in items]
        for user_id, items in filtered_train.items()
    }
    mapped_test = {
        user_raw_to_internal[user_id]: [item_raw_to_internal[item] for item in items]
        for user_id, items in test_filtered.items()
    }

    # 5. Per-user train/validation split of the raw training interactions.
    train_split, valid_split = split_train_validation(
        mapped_train, validation_ratio=validation_ratio, seed=seed
    )

    verify_splits(train_split, valid_split, mapped_test, num_users, num_items)

    # 6. Save processed dataset.
    processed_dir.mkdir(parents=True, exist_ok=True)
    save_interactions(processed_dir / TRAIN_FILE, train_split)
    save_interactions(processed_dir / VALID_FILE, valid_split)
    save_interactions(processed_dir / TEST_FILE, mapped_test)
    save_mapping(processed_dir / USER_MAPPING_FILE, user_internal_to_original)
    save_mapping(processed_dir / ITEM_MAPPING_FILE, item_internal_to_original)

    train_count = sum(len(items) for items in train_split.values())
    valid_count = sum(len(items) for items in valid_split.values())
    test_count = sum(len(items) for items in mapped_test.values())
    total_interactions = train_count + valid_count + test_count
    density = (
        total_interactions / (num_users * num_items) if num_users and num_items else 0.0
    )

    mapping_sources = []
    if raw.user_org_ids is not None:
        mapping_sources.append("user_list.txt")
    if raw.item_org_ids is not None:
        mapping_sources.append("item_list.txt")
    mapping_source = (
        "original ids from " + " + ".join(mapping_sources)
        if mapping_sources
        else "raw integer ids (no user_list/item_list files)"
    )

    stats = {
        "dataset": raw_dir.name,
        "num_users": num_users,
        "num_items": num_items,
        "raw_train_users": len(raw.train.interactions),
        "raw_train_interactions": sum(
            len(items) for items in raw.train.interactions.values()
        ),
        "raw_test_users": len(raw.test.interactions),
        "raw_test_interactions": sum(
            len(items) for items in raw.test.interactions.values()
        ),
        "duplicates_removed": int(duplicates_removed),
        "invalid_records_skipped": int(
            raw.train.stats.get("invalid_lines", 0)
            + raw.test.stats.get("invalid_lines", 0)
        ),
        "blank_lines_skipped": int(
            raw.train.stats.get("blank_lines", 0)
            + raw.test.stats.get("blank_lines", 0)
        ),
        "filtering": filter_stats,
        "test_interactions_dropped": int(test_dropped),
        "validation_ratio": float(validation_ratio),
        "min_user_interactions": int(min_user_interactions),
        "min_item_interactions": int(min_item_interactions),
        "seed": int(seed),
        "splits": {
            "train": {"users": len(train_split), "interactions": train_count},
            "valid": {
                "users": sum(1 for items in valid_split.values() if items),
                "interactions": valid_count,
            },
            "test": {"users": len(mapped_test), "interactions": test_count},
        },
        "total_interactions": int(total_interactions),
        "density": density,
        "mapping_source": mapping_source,
        "split_strategy": (
            f"Per-user random holdout of raw train.txt "
            f"({validation_ratio:.0%} validation, at least 1 item per user, seed={seed}); "
            "raw test.txt is kept as the held-out test split."
        ),
    }

    metadata = {
        key: stats[key]
        for key in (
            "dataset",
            "num_users",
            "num_items",
            "splits",
            "validation_ratio",
            "min_user_interactions",
            "min_item_interactions",
            "seed",
            "density",
            "duplicates_removed",
            "invalid_records_skipped",
            "blank_lines_skipped",
            "filtering",
            "test_interactions_dropped",
            "mapping_source",
            "split_strategy",
        )
    }
    (processed_dir / METADATA_FILE).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    if verbose:
        print_preprocessing_stats(stats, processed_dir)

    return stats


def print_preprocessing_stats(stats: Dict, processed_dir: Path) -> None:
    """Pretty-print preprocessing statistics."""
    splits = stats["splits"]
    print("\nPREPROCESSING STATISTICS")
    print("------------------------")
    print(
        f"Raw train : {stats['raw_train_users']:,} users, "
        f"{stats['raw_train_interactions']:,} interactions"
    )
    print(
        f"Raw test  : {stats['raw_test_users']:,} users, "
        f"{stats['raw_test_interactions']:,} interactions"
    )
    print(
        f"Cleaning  : {stats['duplicates_removed']:,} duplicates removed, "
        f"{stats['invalid_records_skipped']:,} invalid records skipped, "
        f"{stats['blank_lines_skipped']:,} blank lines skipped"
    )
    flt = stats["filtering"]
    print(
        f"Filtering : min_user={stats['min_user_interactions']}, "
        f"min_item={stats['min_item_interactions']} -> removed "
        f"{flt['removed_users']:,} users, {flt['removed_items']:,} items, "
        f"{flt['removed_interactions']:,} interactions"
    )
    print(f"Users     : {stats['num_users']:,}")
    print(f"Items     : {stats['num_items']:,}")
    print(
        f"Train     : {splits['train']['interactions']:,} interactions "
        f"({splits['train']['users']:,} users)"
    )
    print(
        f"Validation: {splits['valid']['interactions']:,} interactions "
        f"({splits['valid']['users']:,} users) "
        f"[ratio={stats['validation_ratio']:.0%}, seed={stats['seed']}]"
    )
    print(
        f"Test      : {splits['test']['interactions']:,} interactions "
        f"({splits['test']['users']:,} users, "
        f"{stats['test_interactions_dropped']:,} dropped by filtering)"
    )
    print(f"Density   : {stats['density']:.6f}")
    print(f"Mappings  : {stats['mapping_source']}")
    print(f"Saved to  : {processed_dir}")
