"""End-to-end tests: small training run, evaluation, recommendation, early stopping."""

import csv
import dataclasses
import math
from pathlib import Path

import pytest

from recommendation.checkpoint import load_checkpoint
from recommendation.evaluate import evaluate_checkpoint
from recommendation.recommend import recommend_for_user
from recommendation.train import train_model


def test_train_model_smoke_run(small_config):
    result = train_model(small_config, verbose=False)

    history = result["history"]
    assert len(history) == 2
    assert [row["epoch"] for row in history] == [1, 2]
    for row in history:
        for key in ("train_loss", "valid_recall", "valid_ndcg", "epoch_time_sec"):
            assert math.isfinite(row[key])
        assert row["epoch_time_sec"] >= 0

    # Best epoch is the one with the best validation Recall@K.
    best_epoch = result["best_epoch"]
    assert best_epoch in (1, 2)
    best_row = history[best_epoch - 1]
    assert result["best_valid_recall"] == pytest.approx(best_row["valid_recall"])
    assert result["best_valid_ndcg"] == pytest.approx(best_row["valid_ndcg"])
    assert result["best_valid_recall"] == pytest.approx(
        max(row["valid_recall"] for row in history)
    )

    # Artifacts on disk.
    assert Path(result["checkpoint_path"]) == small_config.checkpoint_path
    assert small_config.checkpoint_path.exists()
    assert small_config.history_csv_path.exists()
    assert len(result["figure_paths"]) == 3
    for figure in result["figure_paths"]:
        assert Path(figure).exists() and Path(figure).stat().st_size > 0
    assert (small_config.results_dir / "smoke_lightgcn_config.json").exists()

    # Best checkpoint content matches the reported best epoch/metrics.
    loaded = load_checkpoint(small_config.checkpoint_path)
    assert loaded["epoch"] == best_epoch
    assert loaded["embedding_dim"] == small_config.embedding_dim
    assert loaded["n_layers"] == small_config.n_layers
    assert loaded["metrics"]["valid_recall"] == pytest.approx(result["best_valid_recall"])

    with small_config.history_csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert set(rows[0]) == {"epoch", "train_loss", "valid_recall", "valid_ndcg", "epoch_time_sec"}


def test_training_is_reproducible_with_same_seed(small_config):
    first = train_model(small_config, verbose=False)
    second = train_model(small_config, verbose=False)

    for row_a, row_b in zip(first["history"], second["history"]):
        for key in ("train_loss", "valid_recall", "valid_ndcg"):
            assert row_a[key] == pytest.approx(row_b[key], abs=1e-12)
    assert first["best_epoch"] == second["best_epoch"]


def test_early_stopping_stops_when_validation_stalls(small_config, monkeypatch):
    calls = {"count": 0}

    def stalled_evaluate(*args, **kwargs):
        calls["count"] += 1
        return {"recall": 0.1, "ndcg": 0.05, "k": kwargs.get("k", 5), "n_users": 30}

    monkeypatch.setattr("recommendation.train.evaluate", stalled_evaluate)
    config = dataclasses.replace(small_config, epochs=10, early_stopping_patience=1)

    result = train_model(config, verbose=False)

    # Epoch 1 sets the best score, epoch 2 does not improve -> stop after 2 epochs.
    assert len(result["history"]) == 2
    assert result["best_epoch"] == 1
    assert calls["count"] == 2


def test_checkpoint_evaluation_and_recommendation(small_config, processed_dataset):
    train_model(small_config, verbose=False)

    # --- Test evaluation -------------------------------------------------
    test_result = evaluate_checkpoint(small_config, split="test", verbose=False)
    assert Path(test_result["csv_path"]) == small_config.test_results_csv_path
    expected_test_users = sum(1 for items in processed_dataset.test.values() if items)
    assert test_result["metrics"]["n_users"] == expected_test_users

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
    assert int(row["checkpoint_epoch"]) == test_result["checkpoint_epoch"]
    assert int(row["embedding_dim"]) == small_config.embedding_dim
    assert int(row["n_layers"]) == small_config.n_layers

    # --- Validation evaluation uses a separate CSV -----------------------
    valid_result = evaluate_checkpoint(small_config, split="valid", verbose=False)
    expected_valid_users = sum(1 for items in processed_dataset.valid.values() if items)
    assert valid_result["metrics"]["n_users"] == expected_valid_users
    assert Path(valid_result["csv_path"]).exists()
    assert Path(valid_result["csv_path"]) != small_config.test_results_csv_path

    # --- Top-N recommendation --------------------------------------------
    recommendations = recommend_for_user(small_config, user_id=0, top_k=3, verbose=False)
    assert len(recommendations) == 3
    assert [rec["rank"] for rec in recommendations] == [1, 2, 3]
    scores = [rec["score"] for rec in recommendations]
    assert scores == sorted(scores, reverse=True)

    history = set(processed_dataset.train.get(0, [])) | set(
        processed_dataset.valid.get(0, [])
    )
    for rec in recommendations:
        assert rec["item_id"] not in history  # known history is never recommended
        assert rec["original_item_id"] == f"sample_item_{rec['item_id']:04d}"
