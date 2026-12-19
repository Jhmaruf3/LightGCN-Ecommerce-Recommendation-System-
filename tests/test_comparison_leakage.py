"""Leakage, trainer and experiment-script tests for the comparison stage."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from recommendation.baselines import ALL_MODELS, build_model, train_bpr_model
from recommendation.checkpoint import save_checkpoint
from recommendation.config import Config
from recommendation.data_loader import ProcessedDataset
from recommendation.evaluation.checkpoint_eval import evaluate_algorithm_checkpoint
from recommendation.sampler import BPRSampler


# ---------------------------------------------------------------------------
# Sampler: negative sampling and the samples_per_user schedule
# ---------------------------------------------------------------------------
def test_sampler_samples_per_user_and_never_samples_positives_as_negatives():
    interactions = {0: [0, 1], 1: [1, 2], 2: [0, 2], 3: [0, 1, 2]}
    sampler = BPRSampler(interactions, num_users=4, num_items=5, seed=0)

    single = list(sampler.iter_batches(3))
    assert sum(len(users) for users, _, _ in single) == 4
    assert [len(users) for users, _, _ in single] == [3, 1]

    doubled = list(sampler.iter_batches(3, samples_per_user=2))
    assert sum(len(users) for users, _, _ in doubled) == 8
    assert [len(users) for users, _, _ in doubled] == [3, 3, 2]

    for users, positives, negatives in doubled:
        assert users.dtype == np.int64
        for user, positive, negative in zip(users, positives, negatives):
            history = interactions[int(user)]
            assert int(positive) in history
            assert int(negative) not in history
            assert int(negative) != int(positive)

    with pytest.raises(ValueError):
        list(sampler.iter_batches(3, samples_per_user=0))
    with pytest.raises(ValueError):
        list(sampler.iter_batches(0))


# ---------------------------------------------------------------------------
# Shared BPR trainer: artifacts, validate_every, split independence
# ---------------------------------------------------------------------------
def _trainer_config(tmp_path: Path, tag: str, model_type: str, **overrides) -> Config:
    values = dict(
        saved_models_dir=tmp_path / f"models_{tag}",
        results_dir=tmp_path / f"results_{tag}_{model_type}",
        figures_dir=tmp_path / f"figures_{tag}_{model_type}",
        embedding_dim=8,
        n_layers=2,
        lr=0.01,
        weight_decay=1e-4,
        batch_size=16,
        epochs=3,
        top_k=5,
        eval_batch_size=8,
        seed=7,
        ngcf_dropout=0.1,
        experiment_name=f"smoke_{model_type}",
    )
    values.update(overrides)
    return Config(**values)


def test_trainer_artifacts_and_checkpoint_for_mf_bpr_and_ngcf(tmp_path, processed_dataset):
    for model_type in ("mf_bpr", "ngcf"):
        cfg = _trainer_config(tmp_path, "artifacts", model_type, samples_per_user=2)
        result = train_bpr_model(
            model_type, cfg, dataset=processed_dataset, verbose=False
        )
        assert result["model_type"] == model_type
        assert 1 <= result["best_epoch"] <= cfg.epochs
        assert 0.0 <= result["best_valid_recall"] <= 1.0
        assert 0.0 <= result["best_valid_ndcg"] <= 1.0
        assert math.isfinite(result["history"][-1]["train_loss"])

        assert Path(result["checkpoint_path"]) == cfg.checkpoint_path
        assert cfg.checkpoint_path.exists()
        assert cfg.history_csv_path.exists()
        assert (cfg.results_dir / f"{cfg.experiment_name}_config.json").exists()
        assert len(result["figure_paths"]) == 3
        for figure in result["figure_paths"]:
            assert Path(figure).exists()

        with cfg.history_csv_path.open(encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
        # Same history CSV schema as the original LightGCN trainer.
        assert reader.fieldnames == [
            "epoch",
            "train_loss",
            "valid_recall",
            "valid_ndcg",
            "epoch_time_sec",
        ]
        assert len(rows) == cfg.epochs
        assert [int(row["epoch"]) for row in rows] == [1, 2, 3]


def test_trainer_validate_every_skips_intermediate_validation(tmp_path, processed_dataset):
    cfg = _trainer_config(tmp_path, "vevery", "mf_bpr", epochs=4)
    result = train_bpr_model(
        "mf_bpr",
        cfg,
        dataset=processed_dataset,
        validate_every=3,
        save_plots=False,
        verbose=False,
    )
    recalls = [row["valid_recall"] for row in result["history"]]
    ndcgs = [row["valid_ndcg"] for row in result["history"]]
    # Validation runs only at epochs 3 and 4 (last epoch is always validated).
    assert math.isnan(recalls[0]) and math.isnan(ndcgs[0])
    assert math.isnan(recalls[1]) and math.isnan(ndcgs[1])
    assert math.isfinite(recalls[2]) and math.isfinite(ndcgs[2])
    assert math.isfinite(recalls[3]) and math.isfinite(ndcgs[3])
    assert result["best_epoch"] in (3, 4)
    assert result["figure_paths"] == []
    assert cfg.checkpoint_path.exists()

    with cfg.history_csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["valid_recall"] == "nan"
    assert rows[2]["valid_recall"] != "nan"


def _dataset_with_splits(processed, valid, test) -> ProcessedDataset:
    return ProcessedDataset(
        train=processed.train,
        valid=valid,
        test=test,
        num_users=processed.num_users,
        num_items=processed.num_items,
        metadata={},
    )


def _random_split(processed, seed: int):
    rng = np.random.default_rng(seed)
    return {
        user: sorted(rng.choice(processed.num_items, size=2, replace=False).tolist())
        for user in range(processed.num_users)
    }


def test_training_does_not_depend_on_valid_or_test_splits(tmp_path, processed_dataset):
    dataset_a = _dataset_with_splits(
        processed_dataset, processed_dataset.valid, processed_dataset.test
    )
    dataset_b = _dataset_with_splits(
        processed_dataset,
        _random_split(processed_dataset, 123),
        _random_split(processed_dataset, 456),
    )

    for model_type in ("lightgcn", "mf_bpr", "ngcf"):
        trajectories = []
        for tag, dataset in (("a", dataset_a), ("b", dataset_b)):
            cfg = _trainer_config(tmp_path, tag, model_type)
            result = train_bpr_model(
                model_type, cfg, dataset=dataset, save_plots=False, verbose=False
            )
            trajectories.append([row["train_loss"] for row in result["history"]])
        # Same training split -> identical loss trajectory, even though the
        # validation and test interactions are completely different.
        assert np.allclose(trajectories[0], trajectories[1], rtol=0, atol=1e-12), (
            f"{model_type} training depended on validation/test interactions"
        )


def test_validation_checkpoint_eval_does_not_depend_on_test_split(tmp_path, processed_dataset):
    dataset_a = _dataset_with_splits(
        processed_dataset, processed_dataset.valid, processed_dataset.test
    )
    dataset_b = _dataset_with_splits(
        processed_dataset,
        processed_dataset.valid,
        _random_split(processed_dataset, 789),
    )
    for model_type in ("lightgcn", "mf_bpr", "ngcf"):
        tag = f"valid_eval_{model_type}"
        cfg = Config(
            saved_models_dir=tmp_path / f"m_{tag}",
            results_dir=tmp_path / f"r_{tag}",
            figures_dir=tmp_path / f"f_{tag}",
            embedding_dim=8,
            n_layers=2,
            top_k=5,
            eval_batch_size=8,
            experiment_name=tag,
        )
        model = build_model(
            model_type, processed_dataset.num_users, processed_dataset.num_items, cfg
        )
        save_checkpoint(cfg.checkpoint_path, model, epoch=1, config=cfg)

        eval_a = evaluate_algorithm_checkpoint(
            cfg, model_type, split="valid", dataset=dataset_a, verbose=False
        )
        eval_b = evaluate_algorithm_checkpoint(
            cfg, model_type, split="valid", dataset=dataset_b, verbose=False
        )
        assert eval_a["recall"] == pytest.approx(eval_b["recall"], abs=1e-12)
        assert eval_a["ndcg"] == pytest.approx(eval_b["ndcg"], abs=1e-12)


# ---------------------------------------------------------------------------
# Experiment scripts: end-to-end on the tiny dataset and failure reporting
# ---------------------------------------------------------------------------
def _script_args(tmp_path: Path, processed_dir: Path):
    return [
        "--sample",
        "--processed-dir",
        str(processed_dir),
        "--results-dir",
        str(tmp_path / "results"),
        "--figures-dir",
        str(tmp_path / "figures"),
        "--saved-models-dir",
        str(tmp_path / "models"),
    ]


def test_tune_and_compare_scripts_end_to_end(tmp_path, processed_dir):
    from experiments import run_comparison, tune_models

    args = _script_args(tmp_path, processed_dir)
    results = tmp_path / "results"
    figures = tmp_path / "figures"
    models = tmp_path / "models"

    assert tune_models.main(args) == 0
    tuning_csv = results / "sample_tuning_results.csv"
    best_json = results / "sample_best_configs.json"
    assert tuning_csv.exists() and best_json.exists()
    with tuning_csv.open(encoding="utf-8") as handle:
        tuning_rows = list(csv.DictReader(handle))
    assert {row["model"] for row in tuning_rows} == set(ALL_MODELS)
    assert all(row["status"] == "ok" for row in tuning_rows), tuning_rows
    best = json.loads(best_json.read_text(encoding="utf-8"))
    for model in ALL_MODELS:
        assert best[model]["status"] == "ok"
        assert best[model]["hyperparameters"]
    assert best["_meta"]["test_split_used"] is False

    assert run_comparison.main(args) == 0
    results_csv = results / "sample_comparison_results.csv"
    table_md = results / "sample_comparison_table.md"
    assert results_csv.exists() and table_md.exists()
    with results_csv.open(encoding="utf-8") as handle:
        rows = {row["algorithm"]: row for row in csv.DictReader(handle)}
    assert set(rows) == set(ALL_MODELS)
    for model, row in rows.items():
        assert row["status"] == "ok", (model, row["error"])
        assert 0.0 <= float(row["recall_at_20"]) <= 1.0
        assert 0.0 <= float(row["ndcg_at_20"]) <= 1.0
        assert 0.0 <= float(row["validation_recall_at_20"]) <= 1.0
        assert Path(row["checkpoint_path"]).exists()
        assert (models / f"sample_{model}_best.pt").exists()
        with Path(row["test_results_csv"]).open(encoding="utf-8") as handle:
            test_row = list(csv.DictReader(handle))[0]
        assert float(test_row["recall"]) == pytest.approx(
            float(row["recall_at_20"]), abs=1e-6
        )
        assert float(test_row["ndcg"]) == pytest.approx(
            float(row["ndcg_at_20"]), abs=1e-6
        )

    table_text = table_md.read_text(encoding="utf-8")
    for display in ("LightGCN", "MF-BPR", "NGCF", "ItemKNN"):
        assert f"| {display} |" in table_text
    assert "| — | — |" not in table_text  # every algorithm produced real scores

    for filename in (
        "sample_comparison_recall_at_20.png",
        "sample_comparison_ndcg_at_20.png",
        "sample_comparison_training_loss.png",
        "sample_comparison_validation_recall.png",
        "sample_comparison_validation_ndcg.png",
    ):
        assert (figures / filename).exists(), filename

    # --skip-train reuses the saved checkpoints and reproduces the metrics.
    first = {
        model: (row["recall_at_20"], row["ndcg_at_20"]) for model, row in rows.items()
    }
    assert run_comparison.main(args + ["--skip-train"]) == 0
    with results_csv.open(encoding="utf-8") as handle:
        rows_again = {row["algorithm"]: row for row in csv.DictReader(handle)}
    assert {
        model: (row["recall_at_20"], row["ndcg_at_20"])
        for model, row in rows_again.items()
    } == first


def test_run_comparison_reports_failures_without_fabricating_scores(tmp_path, processed_dir):
    from experiments import run_comparison

    results = tmp_path / "results"
    figures = tmp_path / "figures"
    results.mkdir(parents=True)
    best = {
        "mf_bpr": {
            "model_type": "mf_bpr",
            "status": "error",
            "hyperparameters": None,
            "error": "boom",
        }
        # lightgcn is intentionally missing: it was never tuned.
    }
    (results / "sample_best_configs.json").write_text(json.dumps(best), encoding="utf-8")

    args = _script_args(tmp_path, processed_dir) + [
        "--models",
        "mf_bpr",
        "lightgcn",
        "--skip-train",
    ]
    assert run_comparison.main(args) == 1

    with (results / "sample_comparison_results.csv").open(encoding="utf-8") as handle:
        rows = {row["algorithm"]: row for row in csv.DictReader(handle)}
    assert set(rows) == {"mf_bpr", "lightgcn"}
    assert rows["mf_bpr"]["status"] == "error"
    assert rows["mf_bpr"]["recall_at_20"] == ""
    assert rows["mf_bpr"]["ndcg_at_20"] == ""
    assert "tuning failed: boom" in rows["mf_bpr"]["error"]
    assert rows["lightgcn"]["status"] == "error"
    assert rows["lightgcn"]["recall_at_20"] == ""
    assert "no tuned configuration" in rows["lightgcn"]["error"]

    table = (results / "sample_comparison_table.md").read_text(encoding="utf-8")
    assert "| LightGCN | — | — |" in table
    assert "| MF-BPR | — | — |" in table
    assert "tuning failed: boom" in table
    assert not (figures / "sample_comparison_recall_at_20.png").exists()
    assert not (figures / "sample_comparison_ndcg_at_20.png").exists()
