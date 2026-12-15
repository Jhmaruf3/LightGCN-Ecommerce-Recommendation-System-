"""Tests for preprocessing: cleaning, filtering, ID mapping and splitting."""

import json

import pytest

from recommendation.data_loader import load_interaction_file, load_processed_dataset
from recommendation.preprocessing import (
    create_id_mappings,
    deduplicate_interactions,
    filter_interactions,
    preprocess_dataset,
    save_interactions,
    split_train_validation,
    verify_splits,
)


def _pairs(interactions):
    return {(u, i) for u, items in interactions.items() for i in items}


# ---------------------------------------------------------------------------
# Cleaning / filtering
# ---------------------------------------------------------------------------
def test_deduplicate_interactions_preserves_order_and_drops_empty_users():
    clean, removed = deduplicate_interactions({2: [5, 1, 5, 2, 1], 1: [], 0: [3, 3]})
    assert clean == {0: [3], 2: [5, 1, 2]}
    assert removed == 3


def test_filter_interactions_kcore_is_iterative():
    interactions = {0: [1, 2, 3], 1: [1], 2: [2, 3]}
    filtered, stats = filter_interactions(
        interactions, min_user_interactions=2, min_item_interactions=2
    )
    # user 1 (degree 1) is removed -> item 1 drops to degree 1 -> item 1 removed.
    assert filtered == {0: [2, 3], 2: [2, 3]}
    assert stats == {"removed_users": 1, "removed_items": 1, "removed_interactions": 2}


def test_filter_interactions_noop_with_default_thresholds():
    interactions = {0: [0, 1], 1: [1, 2]}
    filtered, stats = filter_interactions(interactions, 1, 1)
    assert filtered == interactions
    assert stats == {"removed_users": 0, "removed_items": 0, "removed_interactions": 0}


def test_filter_interactions_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        filter_interactions({0: [1]}, min_user_interactions=0)


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def test_split_train_validation_is_disjoint_and_complete():
    interactions = {
        0: list(range(20)),
        1: [100, 101, 102],
        2: [200],  # single interaction -> stays in training
    }
    train, valid = split_train_validation(interactions, validation_ratio=0.10, seed=42)

    assert set(train) == set(valid) == set(interactions)
    assert _pairs(train) & _pairs(valid) == set()
    assert _pairs(train) | _pairs(valid) == _pairs(interactions)
    assert len(valid[0]) == 2  # int(20 * 0.10)
    assert len(train[0]) == 18
    assert len(valid[1]) == 1  # at least one validation item
    assert len(train[1]) == 2
    assert valid[2] == []
    assert train[2] == [200]


def test_split_is_reproducible_and_seed_dependent():
    interactions = {u: list(range(u * 10, u * 10 + 10)) for u in range(5)}

    train_a, valid_a = split_train_validation(interactions, 0.3, seed=7)
    train_b, valid_b = split_train_validation(interactions, 0.3, seed=7)
    assert train_a == train_b and valid_a == valid_b

    _, valid_c = split_train_validation(interactions, 0.3, seed=8)
    assert valid_a != valid_c


def test_split_rejects_invalid_ratio():
    with pytest.raises(ValueError):
        split_train_validation({0: [1, 2]}, validation_ratio=0.0)
    with pytest.raises(ValueError):
        split_train_validation({0: [1, 2]}, validation_ratio=1.0)


def test_verify_splits_detects_leakage():
    with pytest.raises(AssertionError):
        verify_splits(train={0: [1]}, valid={0: [1]}, test={}, num_users=1, num_items=2)
    with pytest.raises(AssertionError):
        verify_splits(train={0: [1]}, valid={}, test={0: [1]}, num_users=1, num_items=2)
    # Valid, disjoint splits pass without error.
    verify_splits({0: [1]}, {0: [0]}, {}, num_users=1, num_items=2)


# ---------------------------------------------------------------------------
# ID mapping
# ---------------------------------------------------------------------------
def test_create_id_mappings_makes_ids_continuous():
    raw_to_internal, internal_to_original = create_id_mappings(
        [50, 10, 30, 10], org_ids={10: "orgA", 30: "orgC"}
    )
    assert raw_to_internal == {10: 0, 30: 1, 50: 2}
    assert internal_to_original == {0: "orgA", 1: "orgC", 2: "50"}


# ---------------------------------------------------------------------------
# End-to-end preprocessing
# ---------------------------------------------------------------------------
def test_preprocess_sample_dataset_outputs_and_metadata(sample_raw_dir, processed_dir):
    for name in (
        "train.txt",
        "valid.txt",
        "test.txt",
        "user_mapping.tsv",
        "item_mapping.tsv",
        "metadata.json",
    ):
        assert (processed_dir / name).exists()

    ds = load_processed_dataset(processed_dir)
    assert ds.num_users == 30
    assert ds.num_items == 24

    # No leakage / duplicates.
    train_pairs, valid_pairs, test_pairs = (
        _pairs(ds.train),
        _pairs(ds.valid),
        _pairs(ds.test),
    )
    assert train_pairs & valid_pairs == set()
    assert (train_pairs | valid_pairs) & test_pairs == set()
    for split in (ds.train, ds.valid, ds.test):
        assert sum(len(v) for v in split.values()) == len(_pairs(split))

    # Train + validation reproduce the raw training interactions.
    raw_train = load_interaction_file(sample_raw_dir / "train.txt").interactions
    assert train_pairs | valid_pairs == _pairs(raw_train)

    # Test equals the raw test split.
    raw_test = load_interaction_file(sample_raw_dir / "test.txt").interactions
    assert test_pairs == _pairs(raw_test)

    metadata = json.loads((processed_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["num_users"] == 30
    assert metadata["num_items"] == 24
    assert metadata["seed"] == 42
    assert metadata["validation_ratio"] == 0.10
    assert metadata["splits"]["train"]["interactions"] == len(train_pairs)
    assert metadata["splits"]["valid"]["interactions"] == len(valid_pairs)
    assert metadata["splits"]["test"]["interactions"] == len(test_pairs)

    lines = (processed_dir / "user_mapping.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "internal_id\toriginal_id"
    assert lines[1] == "0\tsample_user_0000"
    assert len(lines) == 31  # header + 30 users


def test_preprocess_handles_noncontiguous_ids_duplicates_and_invalid_records(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    # Users 10, 30, 40; items 100..500; duplicate pairs and malformed lines.
    (raw_dir / "train.txt").write_text(
        "10 100 200 200 300\n"
        "oops line\n"
        "30 200 400\n"
        "\n"
        "40 300 500\n"
        "10 100 400\n",  # duplicate user line + duplicate pair (10,100)
        encoding="utf-8",
    )
    (raw_dir / "test.txt").write_text("10 500\n30 100\n", encoding="utf-8")

    out = tmp_path / "processed"
    stats = preprocess_dataset(raw_dir, out, validation_ratio=0.25, seed=42, verbose=False)

    saved = load_processed_dataset(out)
    # Continuous internal ids 0..2 for users and 0..4 for items.
    assert saved.num_users == 3
    assert saved.num_items == 5
    assert stats["duplicates_removed"] == 2
    assert stats["invalid_records_skipped"] == 1
    assert stats["blank_lines_skipped"] == 1

    user_lines = (out / "user_mapping.tsv").read_text(encoding="utf-8").splitlines()
    assert user_lines[1:] == ["0\t10", "1\t30", "2\t40"]
    item_lines = (out / "item_mapping.tsv").read_text(encoding="utf-8").splitlines()
    assert item_lines[1:] == ["0\t100", "1\t200", "2\t300", "3\t400", "4\t500"]

    # Remapping is consistent with the raw ids.
    expected_pairs = {
        (0, 0), (0, 1), (0, 2),  # user 10 (internal 0)
        (1, 1), (1, 3),          # user 30 (internal 1)
        (2, 2), (2, 4),          # user 40 (internal 2)
        (0, 3),                  # user 10 second line: 100 (dup) + 400
    }
    assert _pairs(saved.train) | _pairs(saved.valid) == expected_pairs
    # Raw test (10, 500) -> (0, 4); (30, 100) -> (1, 0).
    assert _pairs(saved.test) == {(0, 4), (1, 0)}


def test_preprocess_applies_configurable_filtering(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "train.txt").write_text(
        "0 10 20 30\n"
        "1 10 20\n"
        "2 10\n"      # user 2 has 1 interaction -> removed with min_user=2
        "3 40 50\n"   # user 3: items 40, 50 have degree 1 -> user left empty -> removed
        "4 10 30\n",
        encoding="utf-8",
    )
    # Raw test for the kept users may only use kept items (10, 20, 30) that
    # are not already in that user's training list.
    (raw_dir / "test.txt").write_text(
        "1 30 50\n"   # 30 kept, 50 (not a kept item) dropped
        "4 20\n"      # kept
        "2 10\n"      # user 2 filtered out -> dropped
        "3 40\n"      # user 3 filtered out -> dropped
        "0 40\n",     # item 40 filtered out -> dropped
        encoding="utf-8",
    )

    out = tmp_path / "processed"
    stats = preprocess_dataset(
        raw_dir,
        out,
        validation_ratio=0.5,
        min_user_interactions=2,
        min_item_interactions=2,
        seed=1,
        verbose=False,
    )
    saved = load_processed_dataset(out)

    # Users left: 0, 1, 4. Items left: 10, 20, 30 (40, 50 filtered out).
    assert saved.num_users == 3
    assert saved.num_items == 3
    assert stats["filtering"]["removed_users"] == 2
    assert stats["filtering"]["removed_items"] == 2
    assert stats["filtering"]["removed_interactions"] == 3
    assert stats["test_interactions_dropped"] == 4

    user_lines = (out / "user_mapping.tsv").read_text(encoding="utf-8").splitlines()
    assert user_lines[1:] == ["0\t0", "1\t1", "2\t4"]
    item_lines = (out / "item_mapping.tsv").read_text(encoding="utf-8").splitlines()
    assert item_lines[1:] == ["0\t10", "1\t20", "2\t30"]

    # All raw train pairs of the kept users/items are preserved (train + valid).
    assert _pairs(saved.train) | _pairs(saved.valid) == {
        (0, 0), (0, 1), (0, 2),
        (1, 0), (1, 1),
        (2, 0), (2, 2),
    }
    # Only (user 1, item 30) and (user 4, item 20) survive from raw test.txt.
    assert _pairs(saved.test) == {(1, 2), (2, 1)}


def test_save_interactions_roundtrip(tmp_path):
    path = tmp_path / "train.txt"
    interactions = {1: [5, 2], 0: [], 2: [7]}
    save_interactions(path, interactions)
    assert path.read_text(encoding="utf-8") == "0\n1 5 2\n2 7\n"
    assert load_interaction_file(path).interactions == interactions
