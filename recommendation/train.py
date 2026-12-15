"""Training pipeline for LightGCN.

* BPR loss + L2 regularization on layer-0 embeddings.
* Adam optimizer, mini-batch training (one sampled positive and one sampled
  negative item per training user per epoch, see :class:`BPRSampler`).
* Validation Recall@20 / NDCG@20 (full-ranking) after every epoch.
* The best checkpoint (by validation Recall@20, NDCG@20 as tie-breaker) is
  saved to ``saved_models/<experiment>_best.pt``.
* Optional early stopping when validation performance stops improving.
* Per-epoch history is saved as CSV and plotted to ``experiments/figures``.
"""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from .checkpoint import save_checkpoint
from .config import Config
from .data_loader import load_processed_dataset
from .evaluate import evaluate
from .graph_builder import build_normalized_adjacency
from .lightgcn import LightGCN
from .loss import bpr_loss
from .sampler import BPRSampler
from .visualization import plot_training_curves

HISTORY_FIELDS = ["epoch", "train_loss", "valid_recall", "valid_ndcg", "epoch_time_sec"]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_history_csv(history: List[Dict[str, float]], path: Path) -> Path:
    """Write the per-epoch training history to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for row in history:
            writer.writerow(
                {
                    "epoch": int(row["epoch"]),
                    "train_loss": f"{row['train_loss']:.6f}",
                    "valid_recall": f"{row['valid_recall']:.6f}",
                    "valid_ndcg": f"{row['valid_ndcg']:.6f}",
                    "epoch_time_sec": f"{row['epoch_time_sec']:.3f}",
                }
            )
    return path


def train_model(config: Optional[Config] = None, verbose: bool = True) -> Dict:
    """Train a LightGCN model according to ``config``.

    The normalized adjacency is built from the **training** interactions only,
    so neither validation nor test interactions leak into the model.

    Returns:
        Dictionary with the training history, best epoch/metrics, checkpoint
        path, history CSV path and figure paths.
    """
    config = config or Config()

    device = config.resolve_device()
    set_seed(config.seed)

    dataset = load_processed_dataset(config.processed_data_dir)
    num_users, num_items = dataset.num_users, dataset.num_items

    adjacency = build_normalized_adjacency(
        dataset.train, num_users, num_items, device=device
    )
    model = LightGCN(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=config.embedding_dim,
        n_layers=config.n_layers,
        norm_adj=adjacency,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    sampler = BPRSampler(dataset.train, num_users, num_items, seed=config.seed)

    config.saved_models_dir.mkdir(parents=True, exist_ok=True)
    config.results_dir.mkdir(parents=True, exist_ok=True)
    config.figures_dir.mkdir(parents=True, exist_ok=True)
    # Snapshot of the exact configuration used for this run (reproducibility).
    config.save_json(config.results_dir / f"{config.experiment_name}_config.json")

    n_batches = math.ceil(sampler.num_train_users / config.batch_size)
    n_train_interactions = sum(len(items) for items in dataset.train.values())

    if verbose:
        print(
            f"Training LightGCN on {device} | users={num_users:,} items={num_items:,} "
            f"train_interactions={n_train_interactions:,} "
            f"batches_per_epoch={n_batches}"
        )
        print(
            f"embedding_dim={config.embedding_dim} n_layers={config.n_layers} "
            f"lr={config.lr} weight_decay={config.weight_decay} "
            f"batch_size={config.batch_size} epochs={config.epochs} seed={config.seed}"
        )

    history: List[Dict[str, float]] = []
    best_recall, best_ndcg = -1.0, -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    K = config.top_k

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        total_loss = 0.0
        seen_samples = 0

        batch_iterator = sampler.iter_batches(config.batch_size)
        if verbose:
            batch_iterator = tqdm(
                batch_iterator,
                total=n_batches,
                desc=f"Epoch {epoch:03d}/{config.epochs}",
                leave=False,
            )

        for users_np, positives_np, negatives_np in batch_iterator:
            users = torch.as_tensor(users_np, dtype=torch.long, device=device)
            positives = torch.as_tensor(positives_np, dtype=torch.long, device=device)
            negatives = torch.as_tensor(negatives_np, dtype=torch.long, device=device)

            optimizer.zero_grad()

            # One graph propagation per mini-batch, shared by all triples.
            final_embeddings = model.propagate(adjacency)
            initial_embeddings = model.embedding.weight

            loss = bpr_loss(
                final_embeddings[users],
                final_embeddings[num_users + positives],
                final_embeddings[num_users + negatives],
                initial_embeddings[users],
                initial_embeddings[num_users + positives],
                initial_embeddings[num_users + negatives],
                weight_decay=config.weight_decay,
            )
            loss.backward()
            optimizer.step()

            batch_count = int(users.size(0))
            total_loss += float(loss.item()) * batch_count
            seen_samples += batch_count
            if verbose:
                batch_iterator.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / max(seen_samples, 1)

        # Full-ranking validation on the validation split (history = train).
        valid_metrics = evaluate(
            model,
            adjacency,
            targets=dataset.valid,
            history=dataset.train,
            num_items=num_items,
            k=K,
            batch_size=config.eval_batch_size,
            device=device,
        )
        elapsed = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_recall": valid_metrics["recall"],
                "valid_ndcg": valid_metrics["ndcg"],
                "epoch_time_sec": elapsed,
            }
        )

        # Best model selection uses validation Recall@20 (NDCG@20 tie-break).
        improved = (valid_metrics["recall"], valid_metrics["ndcg"]) > (
            best_recall,
            best_ndcg,
        )
        if improved:
            best_recall = valid_metrics["recall"]
            best_ndcg = valid_metrics["ndcg"]
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                config.checkpoint_path,
                model,
                optimizer=optimizer,
                epoch=epoch,
                metrics={
                    "valid_recall": best_recall,
                    "valid_ndcg": best_ndcg,
                    "train_loss": train_loss,
                },
                config=config,
            )
        else:
            epochs_without_improvement += 1

        if verbose:
            print(
                f"Epoch {epoch:03d}/{config.epochs} | train_loss {train_loss:.4f} | "
                f"valid Recall@{K} {valid_metrics['recall']:.4f} | "
                f"valid NDCG@{K} {valid_metrics['ndcg']:.4f} | "
                f"best Recall@{K} {best_recall:.4f} (epoch {best_epoch}) | "
                f"{elapsed:.1f}s"
            )

        if (
            config.early_stopping_patience is not None
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            if verbose:
                print(
                    f"Early stopping at epoch {epoch}: validation Recall@{K} did not "
                    f"improve for {config.early_stopping_patience} consecutive epochs."
                )
            break

    history_csv = save_history_csv(history, config.history_csv_path)
    figure_paths = plot_training_curves(
        history, config.figures_dir, prefix=config.experiment_name, k=K
    )

    if verbose:
        print(
            f"Best epoch: {best_epoch} | valid Recall@{K}: {best_recall:.4f} | "
            f"valid NDCG@{K}: {best_ndcg:.4f}"
        )
        print(f"Saved checkpoint : {config.checkpoint_path}")
        print(f"Saved history CSV: {history_csv}")
        print("Saved figures    :")
        for path in figure_paths:
            print(f"  - {path}")

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_valid_recall": best_recall,
        "best_valid_ndcg": best_ndcg,
        "checkpoint_path": str(config.checkpoint_path),
        "history_csv_path": str(history_csv),
        "figure_paths": [str(path) for path in figure_paths],
        "num_users": num_users,
        "num_items": num_items,
        "config": config.to_dict(),
    }
