"""Tests for dataset loading and ID mapping file parsing."""

import json

import pytest

from recommendation.data_loader import (
    load_interaction_file,
    load_mappings,
    load_processed_dataset,
    load_raw_dataset,
    merge_interactions,
    read_id_list,
)


def test_load_interaction_file_cleans_and_dedupes(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text(
        "0 1 2 2 3\n"      # in-line duplicate item 2
        "\n"               # blank line
        "bad line here\n"  # invalid record
        "1 4\n"            # valid
        "0 5 1\n"          # duplicate user line, item 1 repeats
        "2 -1\n",          # negative item -> invalid
        encoding="utf-8",
    )

    parsed = load_interaction_file(path)

    assert parsed.interactions == {0: [1, 2, 3, 5], 1: [4]}
    assert parsed.stats["blank_lines"] == 1
    assert parsed.stats["invalid_lines"] == 2
    assert parsed.stats["duplicate_pairs_removed"] == 2
    assert parsed.stats["merged_duplicate_users"] == 1
    assert parsed.stats["interactions_loaded"] == 5
    assert parsed.stats["users_loaded"] == 2


def test_load_interaction_file_strict_mode_raises(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("0 1 2\nnot an int\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid record"):
        load_interaction_file(path, strict=True)


def test_load_interaction_file_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_interaction_file(tmp_path / "missing.txt")


def test_read_id_list(tmp_path):
    path = tmp_path / "user_list.txt"
    path.write_text(
        "org_id remap_id\n"
        "A3GT2VY34AXBOJ 0\n"
        "AX54G5AL870Q8 1\n",
        encoding="utf-8",
    )
    assert read_id_list(path) == {0: "A3GT2VY34AXBOJ", 1: "AX54G5AL870Q8"}


def test_read_id_list_invalid_line_raises(tmp_path):
    path = tmp_path / "user_list.txt"
    path.write_text("org_id remap_id\nonly_one_token\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_id_list(path)


def test_load_raw_dataset_requires_train_and_test(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(tmp_path / "does_not_exist")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "train.txt").write_text("0 1 2\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="test.txt"):
        load_raw_dataset(raw_dir)


def test_load_raw_dataset_with_amazon_book_format(sample_raw_dir):
    raw = load_raw_dataset(sample_raw_dir)
    assert raw.train.interactions
    assert raw.test.interactions
    assert raw.user_org_ids is not None and raw.item_org_ids is not None
    assert raw.user_org_ids[0] == "sample_user_0000"
    assert raw.item_org_ids[0] == "sample_item_0000"


def test_load_processed_dataset(processed_dir, processed_dataset):
    ds = processed_dataset
    assert ds.num_users == 30
    assert ds.num_items == 24
    assert ds.metadata["num_users"] == 30
    assert ds.metadata["num_items"] == 24
    counts = ds.interaction_counts()
    assert counts["train"] > 0 and counts["valid"] > 0 and counts["test"] > 0
    assert ds.metadata["splits"]["train"]["interactions"] == counts["train"]
    # every user in the validation split is also a training user
    assert set(ds.train).issuperset(set(ds.valid))

    # Loading twice gives identical data (round-trip through text files).
    again = load_processed_dataset(processed_dir)
    assert again.train == ds.train
    assert again.valid == ds.valid
    assert again.test == ds.test


def test_load_processed_dataset_missing_metadata(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "train.txt").write_text("0 1\n", encoding="utf-8")
    (processed / "valid.txt").write_text("0\n", encoding="utf-8")
    (processed / "test.txt").write_text("0 1\n", encoding="utf-8")
    (processed / "metadata.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="num_users"):
        load_processed_dataset(processed)


def test_load_mappings(processed_dir):
    user_map, item_map = load_mappings(processed_dir)
    assert sorted(user_map) == list(range(30))
    assert sorted(item_map) == list(range(24))
    assert user_map[0] == "sample_user_0000"
    assert item_map[5] == "sample_item_0005"


def test_merge_interactions():
    merged = merge_interactions(
        {0: [3, 1], 1: [2]},
        {0: [2, 3], 2: [4]},
    )
    assert merged == {0: [1, 2, 3], 1: [2], 2: [4]}
    assert merge_interactions(None, {0: [1]}) == {0: [1]}
