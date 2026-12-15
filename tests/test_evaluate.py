"""Tests for full-ranking evaluation (Recall@K / NDCG@K)."""

import csv
import math

import pytest
import torch

from recommendation.checkpoint import save_checkpoint
from recommendation.evaluate import (
    evaluate,
    evaluate_checkpoint,
    ndcg_at_k,
    recall_at_k,
)
from recommendation.graph_builder import build_normalized_adjacency
from recommendation.lightgcn import LightGCN


# ---------------------------------------------------------------------------
# Pure metric helpers
# ---------------------------------------------------------------------------
def test_recall_at_k():
    assert recall_at_k([1, 2, 3], {2, 5}, k=2) == pytest.approx(0.5)
    assert recall_at_k([1, 2, 3], {2, 3}, k=3) == pytest.approx(1.0)
    assert recall_at_k([1, 2, 3], {9}, k=3) == 0.0
    assert recall_at_k([1, 2, 3], set(), k=3) == 0.0


def test_ndcg_at_k():
    assert ndcg_at_k([1, 2, 3], {1}, k=5) == pytest.approx(1.0)
    assert ndcg_at_k([1, 2, 3], {2}, k=5) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([1, 2, 3], {3}, k=5) == pytest.approx(0.5)  # 1 / log2(4)
    assert ndcg_at_k([1, 2, 3], {9}, k=5) == 0.0
    assert ndcg_at_k([1, 2, 3], {2}, k=1) == 0.0
    # Two targets at ranks 2 and 3.
    dcg = 1 / math.log2(3) + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3)
    assert ndcg_at_k([1, 2, 3], {2, 3}, k=5) == pytest.approx(dcg / idcg)
    # Ideal ranking of two targets at ranks 1, 2 gives 1.0.
    assert ndcg_at_k([2, 3, 1], {2, 3}, k=5) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Batched evaluation with a controlled model
# ---------------------------------------------------------------------------
def _controlled_model(user_scales):
    """n_layers=0, dim=1 model: score(u, i) = user_scale[u] * item_value[i].

    Item values for ids 0..3 are 0.1, 0.9, 0.8, 0.7 so the ranking for any
    user with a positive scale is item 1 > item 2 > item 3 > item 0.
    """
    num_users = len(user_scales)
    model = LightGCN(num_users, 4, embedding_dim=1, n_layers=0)
    weights = [[float(scale)] for scale in user_scales] + [[0.1], [0.9], [0.8], [0.7]]
    with torch.no_grad():
        model.embedding.weight.copy_(torch.tensor(weights))
    return model


def test_evaluate_excludes_history_from_candidates():
    model = _controlled_model([1.0])
    adj = build_normalized_adjacency({0: [0]}, 1, 4)

    # Ranking without history: item1 (0.9) > item2 (0.8) > item3 (0.7) > item0 (0.1).
    result = evaluate(model, adj, targets={0: [1]}, history={}, num_items=4, k=1, batch_size=4)
    assert result["recall"] == pytest.approx(1.0)
    assert result["ndcg"] == pytest.approx(1.0)
    assert result["n_users"] == 1
    assert result["k"] == 1

    # Items 1 and 2 are masked -> item 3 becomes the top-1 recommendation.
    result = evaluate(
        model, adj, targets={0: [3]}, history={0: [1, 2]}, num_items=4, k=1, batch_size=4
    )
    assert result["recall"] == pytest.approx(1.0)
    assert result["ndcg"] == pytest.approx(1.0)

    # A target that is in the history is masked out and can never be recommended.
    result = evaluate(
        model, adj, targets={0: [1]}, history={0: [1]}, num_items=4, k=3, batch_size=4
    )
    assert result["recall"] == 0.0
    assert result["ndcg"] == 0.0


def test_evaluate_metrics_are_batched_correctly():
    model = _controlled_model([1.0, 0.5, 2.0])
    adj = build_normalized_adjacency({0: [0], 1: [1], 2: [2]}, 3, 4)
    targets = {0: [1], 1: [2, 3], 2: [0]}
    history = {0: [], 1: [], 2: [1, 2, 3]}

    batched = evaluate(model, adj, targets, history, num_items=4, k=2, batch_size=2)
    single = evaluate(model, adj, targets, history, num_items=4, k=2, batch_size=10)

    # User 0: item 1 ranked first -> recall 1, ndcg 1.
    # User 1: item 2 ranked second of targets {2, 3} -> recall 1/2, ndcg = (1/log2 3) / (1 + 1/log2 3).
    # User 2: items 1,2,3 masked -> item 0 ranked first -> recall 1, ndcg 1.
    ndcg_user1 = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    expected_recall = (1.0 + 0.5 + 1.0) / 3
    expected_ndcg = (1.0 + ndcg_user1 + 1.0) / 3

    assert batched["recall"] == pytest.approx(expected_recall)
    assert batched["ndcg"] == pytest.approx(expected_ndcg)
    assert batched["n_users"] == 3
    assert single["recall"] == pytest.approx(batched["recall"])
    assert single["ndcg"] == pytest.approx(batched["ndcg"])
    assert single["n_users"] == batched["n_users"]


def test_evaluate_ignores_users_without_targets_and_validates_arguments():
    model = _controlled_model([1.0])
    adj = build_normalized_adjacency({0: [0]}, 1, 4)

    result = evaluate(
        model, adj, targets={0: [1], 1: []}, history={}, num_items=4, k=2, batch_size=4
    )
    assert result["n_users"] == 1
    assert result["recall"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        evaluate(model, adj, targets={0: [1]}, history={}, num_items=4, k=0)
    with pytest.raises(ValueError):
        evaluate(model, adj, targets={0: [1]}, history={}, num_items=4, batch_size=0)


# ---------------------------------------------------------------------------
# evaluate_checkpoint
# ---------------------------------------------------------------------------
def test_evaluate_checkpoint_writes_results_csv(small_config, processed_dataset):
    model = LightGCN(
        processed_dataset.num_users,
        processed_dataset.num_items,
        embedding_dim=small_config.embedding_dim,
        n_layers=small_config.n_layers,
    )
    save_checkpoint(small_config.checkpoint_path, model, epoch=3, config=small_config)

    test_result = evaluate_checkpoint(small_config, split="test", verbose=False)
    expected_test_users = sum(1 for items in processed_dataset.test.values() if items)
    assert test_result["metrics"]["n_users"] == expected_test_users
    assert test_result["checkpoint_epoch"] == 3
    assert test_result["csv_path"] == str(small_config.test_results_csv_path)
    assert small_config.test_results_csv_path.exists()

    with small_config.test_results_csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    row = rows[0]
    assert row["experiment"] == "smoke_lightgcn"
    assert row["split"] == "test"
    assert int(row["k"]) == small_config.top_k
    assert float(row["recall"]) == pytest.approx(test_result["metrics"]["recall"], abs=1e-6)
    assert float(row["ndcg"]) == pytest.approx(test_result["metrics"]["ndcg"], abs=1e-6)
    assert int(row["n_users"]) == expected_test_users
    assert int(row["checkpoint_epoch"]) == 3
    assert int(row["embedding_dim"]) == small_config.embedding_dim
    assert int(row["n_layers"]) == small_config.n_layers

    valid_result = evaluate_checkpoint(small_config, split="valid", verbose=False)
    expected_valid_users = sum(1 for items in processed_dataset.valid.values() if items)
    assert valid_result["metrics"]["n_users"] == expected_valid_users
    assert valid_result["csv_path"] == str(
        small_config.results_dir / "smoke_lightgcn_valid_results.csv"
    )


def test_evaluate_checkpoint_rejects_mismatched_dimensions(small_config, processed_dataset):
    model = LightGCN(
        processed_dataset.num_users + 1,
        processed_dataset.num_items,
        embedding_dim=small_config.embedding_dim,
        n_layers=small_config.n_layers,
    )
    save_checkpoint(small_config.checkpoint_path, model, epoch=1)

    with pytest.raises(ValueError, match="do not match"):
        evaluate_checkpoint(small_config, split="test", verbose=False)
    with pytest.raises(ValueError):
        evaluate_checkpoint(small_config, split="bogus", verbose=False)
