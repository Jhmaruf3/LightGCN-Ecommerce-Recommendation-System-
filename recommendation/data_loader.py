"""Dataset loading utilities for the Amazon-Book LightGCN pipeline.

The official LightGCN Amazon-Book release uses this text format:

``train.txt`` / ``test.txt``
    One user per line, space separated integer ids::

        0 7202 114 5612 ...
        1 10228 5102 18048 ...

``user_list.txt`` / ``item_list.txt``
    Header line ``org_id remap_id`` followed by lines mapping the original
    Amazon ids (strings) to the remapped integer ids used in train/test::

        org_id remap_id
        A3GT2VY34AXBOJ 0

These loaders accept that format, and are also tolerant towards malformed
records (blank lines, non-integer tokens, duplicated users/items) so that
slightly corrupted data files do not silently produce wrong statistics.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

TRAIN_FILE = "train.txt"
VALID_FILE = "valid.txt"
TEST_FILE = "test.txt"
USER_LIST_FILE = "user_list.txt"
ITEM_LIST_FILE = "item_list.txt"
METADATA_FILE = "metadata.json"
USER_MAPPING_FILE = "user_mapping.tsv"
ITEM_MAPPING_FILE = "item_mapping.tsv"


@dataclass
class ParsedInteractions:
    """Result of parsing an interaction file.

    Attributes:
        interactions: Mapping ``user_id -> [item_id, ...]`` with duplicates
            within a user removed while preserving first-seen order.
        stats: Counters describing the parsing outcome (lines read, skipped
            invalid lines, removed duplicates, ...).
    """

    interactions: Dict[int, List[int]]
    stats: Dict[str, int] = field(default_factory=dict)


@dataclass
class RawDataset:
    """Raw Amazon-Book files loaded from disk."""

    train: ParsedInteractions
    test: ParsedInteractions
    user_org_ids: Optional[Dict[int, str]] = None  # remap_id -> original id
    item_org_ids: Optional[Dict[int, str]] = None  # remap_id -> original id


@dataclass
class ProcessedDataset:
    """Preprocessed dataset ready for graph construction and evaluation."""

    train: Dict[int, List[int]]
    valid: Dict[int, List[int]]
    test: Dict[int, List[int]]
    num_users: int
    num_items: int
    metadata: Dict = field(default_factory=dict)

    def interaction_counts(self) -> Dict[str, int]:
        """Number of interactions in each split."""
        return {
            "train": sum(len(items) for items in self.train.values()),
            "valid": sum(len(items) for items in self.valid.values()),
            "test": sum(len(items) for items in self.test.values()),
        }


def load_interaction_file(path: Path, *, strict: bool = False) -> ParsedInteractions:
    """Load a ``user_id item_id ...`` interaction file.

    Blank lines are skipped. Records with negative or non-integer tokens are
    skipped with a warning unless ``strict`` is True, in which case a
    ``ValueError`` is raised. Duplicate ``(user, item)`` pairs (both within a
    line and across duplicate user lines) are removed and counted.

    Args:
        path: Path to the interaction file.
        strict: Raise on malformed records instead of skipping them.

    Returns:
        A :class:`ParsedInteractions` with clean per-user item lists and
        parsing statistics.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Interaction file not found: {path}")

    interactions: Dict[int, List[int]] = {}
    stats = {
        "lines_read": 0,
        "blank_lines": 0,
        "invalid_lines": 0,
        "duplicate_pairs_removed": 0,
        "merged_duplicate_users": 0,
        "interactions_loaded": 0,
        "users_loaded": 0,
    }

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stats["lines_read"] += 1
            tokens = raw_line.strip().split()

            if not tokens:
                stats["blank_lines"] += 1
                continue

            try:
                user_id = int(tokens[0])
                items = [int(token) for token in tokens[1:]]
            except ValueError as exc:
                message = f"Invalid record at {path}:{line_number}: {exc}"
                if strict:
                    raise ValueError(message) from exc
                stats["invalid_lines"] += 1
                logger.warning("Skipping %s", message)
                continue

            if user_id < 0 or any(item < 0 for item in items):
                message = f"Negative id at {path}:{line_number}"
                if strict:
                    raise ValueError(message)
                stats["invalid_lines"] += 1
                logger.warning("Skipping %s", message)
                continue

            # Remove duplicates inside the line while preserving order.
            unique_items = list(dict.fromkeys(items))
            stats["duplicate_pairs_removed"] += len(items) - len(unique_items)

            if user_id in interactions:
                # Merge duplicate user records instead of dropping data.
                stats["merged_duplicate_users"] += 1
                existing = interactions[user_id]
                existing_set = set(existing)
                for item in unique_items:
                    if item in existing_set:
                        stats["duplicate_pairs_removed"] += 1
                    else:
                        existing_set.add(item)
                        existing.append(item)
            else:
                interactions[user_id] = unique_items

    stats["users_loaded"] = len(interactions)
    stats["interactions_loaded"] = sum(len(items) for items in interactions.values())
    return ParsedInteractions(interactions=interactions, stats=stats)


def read_id_list(path: Path) -> Dict[int, str]:
    """Read a ``user_list.txt`` / ``item_list.txt`` mapping file.

    Returns:
        Mapping ``remap_id (int) -> org_id (str)``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ID list file not found: {path}")

    mapping: Dict[int, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            tokens = raw_line.strip().split()
            if not tokens:
                continue
            # Skip the header line ("org_id remap_id").
            if line_number == 1 and tokens[0].lower() == "org_id":
                continue
            if len(tokens) != 2:
                raise ValueError(f"Invalid id list record at {path}:{line_number}: {raw_line!r}")
            org_id, remap_token = tokens
            try:
                remap_id = int(remap_token)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid remap id at {path}:{line_number}: {remap_token!r}"
                ) from exc
            if remap_id in mapping and mapping[remap_id] != org_id:
                raise ValueError(f"Remap id {remap_id} defined twice in {path}")
            mapping[remap_id] = org_id
    return mapping


def load_raw_dataset(raw_dir: Path) -> RawDataset:
    """Load the raw Amazon-Book dataset directory.

    ``train.txt`` and ``test.txt`` are required. ``user_list.txt`` and
    ``item_list.txt`` are optional; when absent, original ids fall back to
    the raw integer ids.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}. "
            "Place the Amazon-Book files (train.txt, test.txt, user_list.txt, "
            "item_list.txt) in this directory -- see README.md for details."
        )
    for name in (TRAIN_FILE, TEST_FILE):
        if not (raw_dir / name).exists():
            raise FileNotFoundError(
                f"Missing required dataset file: {raw_dir / name}. "
                "See README.md for how to obtain the Amazon-Book dataset."
            )

    train = load_interaction_file(raw_dir / TRAIN_FILE)
    test = load_interaction_file(raw_dir / TEST_FILE)
    user_list = raw_dir / USER_LIST_FILE
    item_list = raw_dir / ITEM_LIST_FILE
    user_org_ids = read_id_list(user_list) if user_list.exists() else None
    item_org_ids = read_id_list(item_list) if item_list.exists() else None

    return RawDataset(
        train=train,
        test=test,
        user_org_ids=user_org_ids,
        item_org_ids=item_org_ids,
    )


def load_processed_dataset(processed_dir: Path) -> ProcessedDataset:
    """Load a processed dataset written by ``recommendation.preprocessing``."""
    processed_dir = Path(processed_dir)
    if not processed_dir.is_dir():
        raise FileNotFoundError(
            f"Processed dataset directory not found: {processed_dir}. "
            "Run 'python main.py preprocess' first."
        )
    for name in (TRAIN_FILE, VALID_FILE, TEST_FILE, METADATA_FILE):
        if not (processed_dir / name).exists():
            raise FileNotFoundError(
                f"Missing processed file: {processed_dir / name}. "
                "Run 'python main.py preprocess' to (re)build the processed dataset."
            )

    metadata = json.loads((processed_dir / METADATA_FILE).read_text(encoding="utf-8"))
    if "num_users" not in metadata or "num_items" not in metadata:
        raise ValueError(
            f"{processed_dir / METADATA_FILE} must define 'num_users' and 'num_items'. "
            "Re-run 'python main.py preprocess'."
        )

    train = load_interaction_file(processed_dir / TRAIN_FILE).interactions
    valid = load_interaction_file(processed_dir / VALID_FILE).interactions
    test = load_interaction_file(processed_dir / TEST_FILE).interactions

    return ProcessedDataset(
        train=train,
        valid=valid,
        test=test,
        num_users=int(metadata["num_users"]),
        num_items=int(metadata["num_items"]),
        metadata=metadata,
    )


def load_mappings(processed_dir: Path) -> Tuple[Dict[int, str], Dict[int, str]]:
    """Load saved user/item ID mappings (internal id -> original id).

    Returns:
        ``(user_id_map, item_id_map)`` dictionaries.
    """
    processed_dir = Path(processed_dir)

    def _read_mapping(path: Path) -> Dict[int, str]:
        if not path.exists():
            raise FileNotFoundError(
                f"Mapping file not found: {path}. Run 'python main.py preprocess' first."
            )
        mapping: Dict[int, str] = {}
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.rstrip("\n")
                if not line:
                    continue
                if line_number == 1 and line.startswith("internal_id\t"):
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    raise ValueError(f"Invalid mapping record at {path}:{line_number}")
                mapping[int(parts[0])] = parts[1]
        return mapping

    return (
        _read_mapping(processed_dir / USER_MAPPING_FILE),
        _read_mapping(processed_dir / ITEM_MAPPING_FILE),
    )


def invert_mapping(mapping: Dict[int, str]) -> Dict[str, int]:
    """Invert an ``id -> original_id`` mapping."""
    return {original: internal for internal, original in mapping.items()}


def merge_interactions(
    *splits: Optional[Dict[int, List[int]]],
) -> Dict[int, List[int]]:
    """Merge several interaction dicts per user (sorted, duplicate-free items).

    Used to build the full known user history (e.g. train + validation) that
    must be excluded when evaluating on the test split.
    """
    merged: Dict[int, set] = {}
    for split in splits:
        if not split:
            continue
        for user_id, items in split.items():
            merged.setdefault(user_id, set()).update(items)
    return {
        user_id: sorted(items)
        for user_id, items in sorted(merged.items())
    }
