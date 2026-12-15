"""Full-ranking evaluation for LightGCN.

The same implementation is used for validation and test evaluation:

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
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import torch

from .checkpoint import load_checkpoint
from .config import Config
from .data_loader import load_processed_dataset, merge_interactions
from .graph_builder import build_normalized_adjacency

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metric helpers (single user)
# ---------------------------------------------------------------------------
def recall_at_k(
    ranked_items: Sequence[int], target_items: Iterable[int], k: int = 20
) -> float:
    """Recall@K for one user: fraction of target items found in the top-K list."""
    targets = set(target_items)
    if not targets:
        return 0.0
    top_k = list(ranked_items)[:k]
    hits = sum(1 for item in top_k if item in targets)
    return hits / len(targets)


def ndcg_at_k(
    ranked_items: Sequence[int], target_items: Iterable[int], k: int = 20
) -> float:
    """NDCG@K for one user with binary relevance."""
    targets = set(target_items)
    if not targets:
        return 0.0

    dcg = 0.0
    for rank, item in enumerate(list(ranked_items)[:k], start=1):
        if item in targets:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(targets), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ---------------------------------------------------------------------------
# Batched full-ranking evaluation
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
    run_device = user_embeddings.device
    item_embeddings_t = item_embeddings.t().contiguous()

    # Only users with at least one held-out target contribute to the metrics.
    eval_users = sorted(
        user_id
        for user_id, items in targets.items()
        if items and 0 <= user_id < model.num_users
    )
    if not eval_users:
        if was_training:
            model.train()
        return {"recall": 0.0, "ndcg": 0.0, "k": int(k), "n_users": 0}

    top_k = min(k, num_items)
    total_recall = 0.0
    total_ndcg = 0.0
    n_evaluated = 0

    for start in range(0, len(eval_users), batch_size):
        batch_users = eval_users[start : start + batch_size]
        user_index = torch.as_tensor(batch_users, dtype=torch.long, device=run_device)

        # Scores for every candidate item: (batch, num_items).
        scores = user_embeddings[user_index] @ item_embeddings_t

        # Mask items already seen by each user before ranking.
        for row, user_id in enumerate(batch_users):
            seen = history.get(user_id)
            if seen:
                seen_index = torch.as_tensor(
                    sorted({int(item) for item in seen}),
                    dtype=torch.long,
                    device=run_device,
                )
                scores[row, seen_index] = float("-inf")

        topk_indices = torch.topk(scores, k=top_k, dim=1).indices.cpu().tolist()

        for row, user_id in enumerate(batch_users):
            ranked = topk_indices[row]
            target_items = targets[user_id]
            total_recall += recall_at_k(ranked, target_items, top_k)
            total_ndcg += ndcg_at_k(ranked, target_items, top_k)
            n_evaluated += 1

    if was_training:
        model.train()

    return {
        "recall": total_recall / n_evaluated,
        "ndcg": total_ndcg / n_evaluated,
        "k": int(k),
        "n_users": int(n_evaluated),
    }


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
