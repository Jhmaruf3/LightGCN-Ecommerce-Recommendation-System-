"""Checkpoint evaluation for every algorithm in the comparison.

One function evaluates a saved checkpoint of any algorithm (LightGCN,
MF-BPR, NGCF, ItemKNN) with the **same** full-ranking protocol:

* ``split="valid"``: targets = validation interactions, masked history =
  training interactions.
* ``split="test"``: targets = test interactions, masked history = training +
  validation interactions (the full known history before test).

The metrics always come from :func:`recommendation.evaluation.evaluate_ranking`
with the shared Recall@K / NDCG@K code, so every algorithm sees the same
candidate items, the same masking and the same metric definitions.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import torch

from ..baselines.common import (
    build_adjacency,
    final_embeddings,
    validate_model_type,
)
from ..baselines.item_knn import item_knn_scorer, load_item_knn_checkpoint
from ..checkpoint import load_checkpoint
from ..config import Config
from ..data_loader import load_processed_dataset, merge_interactions
from ..graph_builder import build_interaction_matrix
from .evaluator import embeddings_scorer, evaluate_ranking


def evaluate_algorithm_checkpoint(
    config: Config,
    model_type: str,
    split: str = "test",
    checkpoint_path: Optional[Path] = None,
    dataset=None,
    verbose: bool = True,
) -> Dict:
    """Evaluate a saved checkpoint of ``model_type`` on the valid or test split."""
    validate_model_type(model_type)
    if split not in ("valid", "test"):
        raise ValueError("split must be 'valid' or 'test'")

    dataset = dataset or load_processed_dataset(config.processed_data_dir)
    device = config.resolve_device()
    ckpt_path = Path(checkpoint_path) if checkpoint_path else config.checkpoint_path
    num_users, num_items = dataset.num_users, dataset.num_items

    if split == "valid":
        targets = dataset.valid
        history = dataset.train
    else:
        targets = dataset.test
        history = merge_interactions(dataset.train, dataset.valid)

    if model_type == "item_knn":
        loaded = load_item_knn_checkpoint(ckpt_path)
        model = loaded["model"]
        if model.num_users != num_users or model.num_items != num_items:
            raise ValueError(
                "Checkpoint dimensions "
                f"(users={model.num_users}, items={model.num_items}) do not match the "
                f"processed dataset (users={num_users}, items={num_items})."
            )
        # The ItemKNN profile is built from training interactions only; the
        # evaluator masks the known history (train, or train + valid for test).
        train_matrix = build_interaction_matrix(dataset.train, num_users, num_items)
        scorer = item_knn_scorer(model, train_matrix)
        embedding_dim, n_layers = 0, 0
    else:
        loaded = load_checkpoint(ckpt_path, device=device)
        model = loaded["model"]
        checkpoint_type = loaded.get("model_type", "lightgcn")
        if checkpoint_type != model_type:
            raise ValueError(
                f"Checkpoint at {ckpt_path} contains a {checkpoint_type!r} model, "
                f"expected {model_type!r}."
            )
        if model.num_users != num_users or model.num_items != num_items:
            raise ValueError(
                "Checkpoint dimensions "
                f"(users={model.num_users}, items={model.num_items}) do not match the "
                f"processed dataset (users={num_users}, items={num_items})."
            )
        adjacency = build_adjacency(model_type, dataset.train, num_users, num_items, device=device)
        model.eval()
        with torch.no_grad():
            user_embeddings, item_embeddings = final_embeddings(model, adjacency)
        scorer = embeddings_scorer(user_embeddings, item_embeddings)
        embedding_dim, n_layers = int(model.embedding_dim), int(model.n_layers)

    metrics = evaluate_ranking(
        scorer,
        targets=targets,
        history=history,
        num_items=num_items,
        k=config.top_k,
        batch_size=config.eval_batch_size,
        num_users=num_users,
    )

    config.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (
        config.test_results_csv_path
        if split == "test"
        else config.results_dir / f"{config.experiment_name}_valid_results.csv"
    )
    epoch = loaded.get("epoch")
    row = {
        "experiment": config.experiment_name,
        "model_type": model_type,
        "split": split,
        "k": metrics["k"],
        "recall": f"{metrics['recall']:.6f}",
        "ndcg": f"{metrics['ndcg']:.6f}",
        "n_users": metrics["n_users"],
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": "" if epoch is None else epoch,
        "embedding_dim": embedding_dim,
        "n_layers": n_layers,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    if verbose:
        k = metrics["k"]
        print(
            f"Evaluation [{model_type} | {split}] - Recall@{k}: {metrics['recall']:.4f} | "
            f"NDCG@{k}: {metrics['ndcg']:.4f} | users: {metrics['n_users']:,} | "
            f"checkpoint epoch: {epoch}"
        )
        print(f"Saved results to {csv_path}")

    return {
        "metrics": metrics,
        "recall": float(metrics["recall"]),
        "ndcg": float(metrics["ndcg"]),
        "k": int(metrics["k"]),
        "n_users": int(metrics["n_users"]),
        "csv_path": str(csv_path),
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": epoch,
        "model_type": model_type,
        "split": split,
    }
