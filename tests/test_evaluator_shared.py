"""Tests for the shared evaluator and algorithm-agnostic checkpoint evaluation."""

import csv

import pytest
import torch

from recommendation.baselines import (
    ItemKNN,
    MFBPR,
    build_adjacency,
    build_model,
    final_embeddings,
    save_item_knn_checkpoint,
)
from recommendation.baselines.item_knn import item_knn_scorer
from recommendation.checkpoint import save_checkpoint
from recommendation.config import Config
from recommendation.data_loader import ProcessedDataset
from recommendation.evaluate import evaluate
from recommendation.evaluation import (
    embeddings_scorer,
    evaluate_ranking,
    ndcg_at_k,
    recall_at_k,
)
from recommendation.evaluation.checkpoint_eval import evaluate_algorithm_checkpoint
from recommendation.graph_builder import (
    build_interaction_matrix,
    build_normalized_adjacency,
)
from recommendation.lightgcn import LightGCN


# ---------------------------------------------------------------------------
# Shared evaluator
# ---------------------------------------------------------------------------
def test_evaluate_uses_the_shared_metric_functions():
    import recommendation.evaluate as legacy

    assert legacy.recall_at_k is recall_at_k
    assert legacy.ndcg_at_k is ndcg_at_k


def test_evaluate_ranking_controlled_scores_and_history_masking():
    # One user, 4 items: scores 0.1, 0.9, 0.8, 0.7 -> ranking 1 > 2 > 3 > 0.
    base_scores = torch.tensor([[0.1, 0.9, 0.8, 0.7]])

    def scorer(user_ids):
        return base_scores.clone()

    result = evaluate_ranking(
        scorer, targets={0: [1]}, history={}, num_items=4, k=1, batch_size=4
    )
    assert result["recall"] == pytest.approx(1.0)
    assert result["ndcg"] == pytest.approx(1.0)
    assert result["n_users"] == 1
    assert result["k"] == 1

    # Masking items 1 and 2 makes item 3 the top-1 recommendation.
    result = evaluate_ranking(
        scorer,
        targets={0: [3]},
        history={0: [1, 2]},
        num_items=4,
        k=1,
        batch_size=4,
    )
    assert result["recall"] == pytest.approx(1.0)
    assert result["ndcg"] == pytest.approx(1.0)

    # A target in the user's history is masked and can never be recommended.
    result = evaluate_ranking(
        scorer,
        targets={0: [1]},
        history={0: [1]},
        num_items=4,
        k=3,
        batch_size=4,
    )
    assert result["recall"] == 0.0
    assert result["ndcg"] == 0.0


def test_evaluate_ranking_batching_users_and_argument_validation():
    scores = torch.tensor(
        [
            [0.1, 0.9, 0.8, 0.7],
            [0.5, 0.4, 0.3, 0.2],
            [0.0, 0.1, 0.2, 0.3],
        ]
    )
    seen_batches = []

    def scorer(user_ids):
        seen_batches.append(list(user_ids))
        index = torch.as_tensor(list(user_ids), dtype=torch.long)
        return scores[index]

    targets = {0: [1], 1: [0, 3], 2: [3], 3: []}  # user 3 has no targets
    history = {0: [], 1: [2], 2: [0, 1, 2]}

    batched = evaluate_ranking(
        scorer, targets, history, num_items=4, k=2, batch_size=2, num_users=4
    )
    single = evaluate_ranking(
        scorer, targets, history, num_items=4, k=2, batch_size=10, num_users=4
    )
    assert batched["n_users"] == 3
    assert batched["recall"] == pytest.approx(single["recall"])
    assert batched["ndcg"] == pytest.approx(single["ndcg"])
    assert seen_batches[0] == [0, 1]  # only users with targets are scored
    assert seen_batches[1] == [2]

    # Users outside num_users bound or without targets are skipped entirely.
    bounded = evaluate_ranking(
        scorer,
        {0: [1], 2: [3], 9: [0]},
        history={},
        num_items=4,
        k=2,
        batch_size=4,
        num_users=4,
    )
    assert bounded["n_users"] == 2

    empty = evaluate_ranking(scorer, {}, {}, num_items=4, k=2, batch_size=4)
    assert empty == {"recall": 0.0, "ndcg": 0.0, "k": 2, "n_users": 0}

    with pytest.raises(ValueError):
        evaluate_ranking(scorer, targets, history, num_items=4, k=0)
    with pytest.raises(ValueError):
        evaluate_ranking(scorer, targets, history, num_items=4, batch_size=0)
    with pytest.raises(ValueError):
        evaluate_ranking(scorer, targets, history, num_items=0)


def test_legacy_evaluate_matches_shared_evaluator_for_lightgcn(processed_dataset):
    dataset = processed_dataset
    num_users, num_items = dataset.num_users, dataset.num_items
    torch.manual_seed(0)
    model = LightGCN(num_users, num_items, embedding_dim=8, n_layers=2)
    adjacency = build_normalized_adjacency(dataset.train, num_users, num_items)

    legacy = evaluate(
        model,
        adjacency,
        targets=dataset.valid,
        history=dataset.train,
        num_items=num_items,
        k=5,
        batch_size=8,
    )
    shared = evaluate_ranking(
        embeddings_scorer(*model.get_user_item_embeddings(adjacency)),
        targets=dataset.valid,
        history=dataset.train,
        num_items=num_items,
        k=5,
        batch_size=8,
        num_users=num_users,
    )
    assert legacy["recall"] == pytest.approx(shared["recall"], abs=1e-12)
    assert legacy["ndcg"] == pytest.approx(shared["ndcg"], abs=1e-12)
    assert legacy["n_users"] == shared["n_users"]


# ---------------------------------------------------------------------------
# Algorithm-agnostic checkpoint evaluation
# ---------------------------------------------------------------------------
def _config_for(small_config: Config, experiment_name: str) -> Config:
    data = small_config.to_dict()
    data["experiment_name"] = experiment_name
    return Config.from_dict(data)


def test_evaluate_algorithm_checkpoint_matches_shared_evaluator(small_config, processed_dataset):
    dataset = processed_dataset
    num_users, num_items = dataset.num_users, dataset.num_items
    torch.manual_seed(0)

    for model_type in ("lightgcn", "mf_bpr", "ngcf"):
        cfg = _config_for(small_config, f"smoke_{model_type}")
        adjacency = build_adjacency(model_type, dataset.train, num_users, num_items)
        model = build_model(model_type, num_users, num_items, cfg, adjacency)
        save_checkpoint(
            cfg.checkpoint_path,
            model,
            epoch=2,
            metrics={"valid_recall": 0.1, "valid_ndcg": 0.05},
            config=cfg,
        )

        model.eval()
        with torch.no_grad():
            user_e, item_e = final_embeddings(model, adjacency)
        expected_valid = evaluate_ranking(
            embeddings_scorer(user_e, item_e),
            targets=dataset.valid,
            history=dataset.train,
            num_items=num_items,
            k=cfg.top_k,
            batch_size=cfg.eval_batch_size,
            num_users=num_users,
        )

        valid_eval = evaluate_algorithm_checkpoint(
            cfg, model_type, split="valid", dataset=dataset, verbose=False
        )
        assert valid_eval["recall"] == pytest.approx(expected_valid["recall"], abs=1e-9)
        assert valid_eval["ndcg"] == pytest.approx(expected_valid["ndcg"], abs=1e-9)
        assert valid_eval["checkpoint_epoch"] == 2
        assert valid_eval["n_users"] == expected_valid["n_users"]

        test_eval = evaluate_algorithm_checkpoint(
            cfg, model_type, split="test", dataset=dataset, verbose=False
        )
        assert test_eval["csv_path"] == str(cfg.test_results_csv_path)
        with cfg.test_results_csv_path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        row = rows[0]
        assert row["model_type"] == model_type
        assert row["experiment"] == cfg.experiment_name
        assert row["split"] == "test"
        assert int(row["k"]) == cfg.top_k
        assert float(row["recall"]) == pytest.approx(test_eval["recall"], abs=1e-6)
        assert float(row["ndcg"]) == pytest.approx(test_eval["ndcg"], abs=1e-6)
        assert int(row["checkpoint_epoch"]) == 2
        assert int(row["embedding_dim"]) == cfg.embedding_dim

    # ItemKNN goes through the same evaluator and the same CSV format.
    knn_cfg = _config_for(small_config, "smoke_item_knn")
    knn = ItemKNN(k_neighbors=5).fit(dataset.train, num_users, num_items)
    save_item_knn_checkpoint(
        knn_cfg.checkpoint_path,
        knn,
        metrics={"valid_recall": 0.1, "valid_ndcg": 0.05},
        config=knn_cfg,
    )
    history_matrix = build_interaction_matrix(dataset.train, num_users, num_items)
    expected_knn = evaluate_ranking(
        item_knn_scorer(knn, history_matrix),
        targets=dataset.valid,
        history=dataset.train,
        num_items=num_items,
        k=knn_cfg.top_k,
        batch_size=knn_cfg.eval_batch_size,
        num_users=num_users,
    )
    knn_eval = evaluate_algorithm_checkpoint(
        knn_cfg, "item_knn", split="valid", dataset=dataset, verbose=False
    )
    assert knn_eval["recall"] == pytest.approx(expected_knn["recall"], abs=1e-9)
    assert knn_eval["ndcg"] == pytest.approx(expected_knn["ndcg"], abs=1e-9)
    assert knn_eval["checkpoint_epoch"] is None
    with knn_cfg.results_dir.joinpath("smoke_item_knn_valid_results.csv").open(encoding="utf-8") as handle:
        row = list(csv.DictReader(handle))[0]
    assert row["model_type"] == "item_knn"
    assert row["checkpoint_epoch"] == ""
    assert int(row["embedding_dim"]) == 0
    assert int(row["n_layers"]) == 0


def test_evaluate_algorithm_checkpoint_rejects_mismatches(small_config, processed_dataset):
    dataset = processed_dataset
    cfg = _config_for(small_config, "mismatch")
    model = build_model(
        "lightgcn", dataset.num_users, dataset.num_items, cfg
    )
    save_checkpoint(cfg.checkpoint_path, model, epoch=1, config=cfg)

    with pytest.raises(ValueError, match="expected 'mf_bpr'"):
        evaluate_algorithm_checkpoint(
            cfg, "mf_bpr", split="valid", dataset=dataset, verbose=False
        )
    with pytest.raises(ValueError):
        evaluate_algorithm_checkpoint(
            cfg, "lightgcn", split="bogus", dataset=dataset, verbose=False
        )
    with pytest.raises(ValueError):
        evaluate_algorithm_checkpoint(
            cfg, "bogus", split="valid", dataset=dataset, verbose=False
        )


def test_test_split_masks_train_and_valid_history(tmp_path):
    # Controlled MF-BPR: item scores for user 0 are 0.9, 0.8, 0.7, 0.6.
    dataset = ProcessedDataset(
        train={0: [1]},
        valid={0: [2]},
        test={0: [0, 3]},
        num_users=1,
        num_items=4,
        metadata={},
    )
    cfg = Config(
        saved_models_dir=tmp_path / "models",
        results_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        embedding_dim=4,
        top_k=1,
        eval_batch_size=4,
        experiment_name="mask_check",
    )
    model = MFBPR(1, 4, embedding_dim=4)
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        model.item_embedding.weight.copy_(
            torch.tensor(
                [
                    [0.9, 0.0, 0.0, 0.0],
                    [0.8, 0.0, 0.0, 0.0],
                    [0.7, 0.0, 0.0, 0.0],
                    [0.6, 0.0, 0.0, 0.0],
                ]
            )
        )
    save_checkpoint(cfg.checkpoint_path, model, epoch=1, config=cfg)

    # Validation: targets={0: [2]}, masked history = train {1}; top-1 is item 0.
    valid = evaluate_algorithm_checkpoint(
        cfg, "mf_bpr", split="valid", dataset=dataset, verbose=False
    )
    assert valid["recall"] == 0.0  # target item 2 is not the top-1 item (item 0)

    # Test: targets={0: [0, 3]}, masked history = train + valid = {1, 2}.
    # Unmasked top-1 would be item 2 (not a target) -> recall 0.
    # With train + valid masked the top-1 is item 0 -> recall 1/2.
    test = evaluate_algorithm_checkpoint(
        cfg, "mf_bpr", split="test", dataset=dataset, verbose=False
    )
    assert test["recall"] == pytest.approx(0.5)
    assert test["n_users"] == 1
