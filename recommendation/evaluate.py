"""Full-ranking evaluation for LightGCN (and, through the shared evaluator,
for every other algorithm in the comparison).

The metric definitions and the batched full-ranking evaluation live in
:mod:`recommendation.evaluation` and are shared by LightGCN, MF-BPR, ItemKNN
and NGCF:

* For every evaluated user all candidate items are scored (no sampled
  negatives) and the user's known history is excluded (masked to ``-inf``).
* Items are ranked by descending score and Recall@K / NDCG@K are computed.
* Users are processed in batches to keep memory usage bounded.

Recall@K = |targets in top-K| / |targets|
NDCG@K   = DCG@K / IDCG@K with binary relevance and
           DCG@K = sum_{hit at rank r <= K} 1 / log2(r + 1)
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import torch

from .checkpoint import load_checkpoint
from .config import Config
from .data_loader import load_processed_dataset, merge_interactions
from .evaluation.evaluator import embeddings_scorer, evaluate_ranking
from .evaluation.metrics import ndcg_at_k, recall_at_k
from .graph_builder import build_normalized_adjacency

logger = logging.getLogger(__name__)

__all__ = [
    "recall_at_k",
    "ndcg_at_k",
    "evaluate",
    "evaluate_checkpoint",
]


# ---------------------------------------------------------------------------
# Batched full-ranking evaluation (delegates to the shared evaluator)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    norm_adj: torch.Tensor,
    targets: Mapping[int, Iterable[int]],
    history: Mapping[int, Iterable[int]],
    num_items: int,
    k: int = 20,
    batch_size: int = 512,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate a trained LightGCN model with full-ranking metrics.

    Args:
        model: Trained LightGCN model.
        norm_adj: Normalized sparse adjacency built from the training graph.
        targets: ``user_id -> held-out item ids`` to rank (validation or test).
        history: ``user_id -> known interacted item ids``; these items are
            excluded from the candidate set for that user.
        num_items: Number of items in the catalogue.
        k: Cut-off for Recall@K / NDCG@K.
        batch_size: Number of users scored at once (memory control).
        device: Device to run evaluation on (defaults to the model device).

    Returns:
        Dictionary with ``recall``, ``ndcg``, ``k`` and ``n_users``.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    was_training = model.training
    model.eval()

    user_embeddings, item_embeddings = model.get_user_item_embeddings(norm_adj)
    if device is not None and torch.device(device) != user_embeddings.device:
        user_embeddings = user_embeddings.to(device)
        item_embeddings = item_embeddings.to(device)

    # Same full-ranking protocol and metric code as every other algorithm.
    metrics = evaluate_ranking(
        embeddings_scorer(user_embeddings, item_embeddings),
        targets=targets,
        history=history,
        num_items=num_items,
        k=k,
        batch_size=batch_size,
        num_users=model.num_users,
    )

    if was_training:
        model.train()
    return metrics


# ---------------------------------------------------------------------------
# Evaluate a saved checkpoint and persist results as CSV
# ---------------------------------------------------------------------------
def evaluate_checkpoint(
    config: Config,
    split: str = "test",
    checkpoint_path: Optional[Path] = None,
    verbose: bool = True,
) -> Dict:
    """Load the processed data + checkpoint, evaluate, and save results CSV.

    * ``split="valid"``: targets = validation interactions, excluded history =
      training interactions.
    * ``split="test"``: targets = test interactions, excluded history =
      training + validation interactions (the full known history before test).
    """
    if split not in ("valid", "test"):
        raise ValueError("split must be 'valid' or 'test'")

    dataset = load_processed_dataset(config.processed_data_dir)
    device = config.resolve_device()
    ckpt_path = Path(checkpoint_path) if checkpoint_path else config.checkpoint_path

    loaded = load_checkpoint(ckpt_path, device=device)
    model = loaded["model"]
    if model.num_users != dataset.num_users or model.num_items != dataset.num_items:
        raise ValueError(
            "Checkpoint dimensions "
            f"(users={model.num_users}, items={model.num_items}) do not match the "
            f"processed dataset (users={dataset.num_users}, items={dataset.num_items})."
        )

    adjacency = build_normalized_adjacency(
        dataset.train, dataset.num_users, dataset.num_items, device=device
    )

    if split == "valid":
        targets = dataset.valid
        history = dataset.train
    else:
        targets = dataset.test
        history = merge_interactions(dataset.train, dataset.valid)

    metrics = evaluate(
        model,
        adjacency,
        targets=targets,
        history=history,
        num_items=dataset.num_items,
        k=config.top_k,
        batch_size=config.eval_batch_size,
        device=device,
    )

    config.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (
        config.test_results_csv_path
        if split == "test"
        else config.results_dir / f"{config.experiment_name}_valid_results.csv"
    )
    row = {
        "experiment": config.experiment_name,
        "split": split,
        "k": metrics["k"],
        "recall": f"{metrics['recall']:.6f}",
        "ndcg": f"{metrics['ndcg']:.6f}",
        "n_users": metrics["n_users"],
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": loaded["epoch"],
        "embedding_dim": model.embedding_dim,
        "n_layers": model.n_layers,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
    }
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    if verbose:
        k = metrics["k"]
        print(
            f"Evaluation [{split}] - Recall@{k}: {metrics['recall']:.4f} | "
            f"NDCG@{k}: {metrics['ndcg']:.4f} | users: {metrics['n_users']:,} | "
            f"checkpoint epoch: {loaded['epoch']}"
        )
        print(f"Saved results to {csv_path}")

    return {
        "metrics": metrics,
        "csv_path": str(csv_path),
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": loaded["epoch"],
    }
