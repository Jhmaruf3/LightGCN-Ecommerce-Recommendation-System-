"""Shared BPR training loop for the trainable comparison models.

LightGCN, MF-BPR and NGCF are all trained with the same recipe so that the
comparison is fair:

* the same ``BPRSampler`` (uniform negatives drawn from items the user has
  **not** interacted with in the training split),
* the same ``bpr_loss`` (BPR ranking loss + L2 regularization on the layer-0
  embeddings),
* Adam optimizer, mini-batch updates, identical seed handling,
* full-ranking validation Recall@K / NDCG@K through the shared evaluator
  (targets = validation split, masked history = training split),
* best checkpoint selected by validation Recall@K (NDCG@K tie-break) and
  saved with :func:`recommendation.checkpoint.save_checkpoint`,
* per-epoch history CSV and training-curve figures.

The only difference between LightGCN/NGCF and MF-BPR is where the final and
layer-0 embeddings come from (graph propagation vs. embedding tables).
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from ..checkpoint import save_checkpoint
from ..config import Config
from ..data_loader import load_processed_dataset
from ..evaluation.evaluator import embeddings_scorer, evaluate_ranking
from ..loss import bpr_loss
from ..sampler import BPRSampler
from ..train import save_history_csv, set_seed
from ..visualization import plot_training_curves
from .common import (
    TRAINABLE_MODELS,
    build_adjacency,
    build_model,
    final_embeddings,
    initial_embeddings,
    validate_model_type,
)

#: Pretty names used in console output / figures.
DISPLAY_NAMES = {
    "lightgcn": "LightGCN",
    "mf_bpr": "MF-BPR",
    "ngcf": "NGCF",
    "item_knn": "ItemKNN",
}


def _batch_triples(
    model: torch.nn.Module,
    model_type: str,
    adjacency: Optional[torch.Tensor],
    users: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    num_users: int,
) -> Tuple[torch.Tensor, ...]:
    """Final and layer-0 embeddings of the batch triples (u, pos, neg)."""
    if model_type == "mf_bpr":
        user_final, item_final = final_embeddings(model)
        user_init, item_init = initial_embeddings(model)
        return (
            user_final[users],
            item_final[positives],
            item_final[negatives],
            user_init[users],
            item_init[positives],
            item_init[negatives],
        )

    if model_type == "ngcf":
        # NGCF's final embedding is the concatenation of all layers.  Gather
        # the batch rows from every layer and concatenate only those slices:
        # this equals ``model.propagate(adjacency)[rows]`` but never
        # materialises the full (num_nodes, (K + 1) * d) concatenated
        # embedding or its gradient, which matters on memory-constrained
        # CPU-only machines.
        layers = model.propagate_layers(adjacency)
        user_final = torch.cat([layer[users] for layer in layers], dim=1)
        pos_final = torch.cat([layer[num_users + positives] for layer in layers], dim=1)
        neg_final = torch.cat([layer[num_users + negatives] for layer in layers], dim=1)
        init_all = model.embedding.weight
        return (
            user_final,
            pos_final,
            neg_final,
            init_all[users],
            init_all[num_users + positives],
            init_all[num_users + negatives],
        )

    # LightGCN: one propagation per mini-batch shared by all triples.
    final_all = model.propagate(adjacency)
    init_all = model.embedding.weight
    return (
        final_all[users],
        final_all[num_users + positives],
        final_all[num_users + negatives],
        init_all[users],
        init_all[num_users + positives],
        init_all[num_users + negatives],
    )


def train_bpr_model(
    model_type: str,
    config: Optional[Config] = None,
    dataset=None,
    *,
    validate_every: int = 1,
    save_plots: bool = True,
    verbose: bool = True,
) -> Dict:
    """Train LightGCN, MF-BPR or NGCF with the shared BPR recipe.

    Args:
        model_type: ``"lightgcn"``, ``"mf_bpr"`` or ``"ngcf"``.
        config: Training configuration (defaults to ``Config()``).
        dataset: Optional pre-loaded ``ProcessedDataset`` (loaded from
            ``config.processed_data_dir`` when omitted).
        validate_every: Run full-ranking validation every N epochs (the last
            epoch is always validated). Epochs without validation store NaN in
            the history CSV. Tuning uses this to skip costly intermediate
            evaluations.
        save_plots: Generate per-run training/validation figures.
        verbose: Print progress.

    Returns:
        Dictionary with the training history, best epoch/metrics, checkpoint
        path, history CSV path, figure paths and configuration.
    """
    validate_model_type(model_type, TRAINABLE_MODELS)
    config = config or Config()
    device = config.resolve_device()
    set_seed(config.seed)

    dataset = dataset or load_processed_dataset(config.processed_data_dir)
    num_users, num_items = dataset.num_users, dataset.num_items

    adjacency = build_adjacency(model_type, dataset.train, num_users, num_items, device=device)
    model = build_model(model_type, num_users, num_items, config, adjacency).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    sampler = BPRSampler(dataset.train, num_users, num_items, seed=config.seed)

    config.saved_models_dir.mkdir(parents=True, exist_ok=True)
    config.results_dir.mkdir(parents=True, exist_ok=True)
    config.figures_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(config.results_dir / f"{config.experiment_name}_config.json")

    n_batches = math.ceil(
        sampler.num_train_users * config.samples_per_user / config.batch_size
    )
    n_train_interactions = sum(len(items) for items in dataset.train.values())
    display = DISPLAY_NAMES.get(model_type, model_type)

    if verbose:
        print(
            f"Training {display} on {device} | users={num_users:,} items={num_items:,} "
            f"train_interactions={n_train_interactions:,} "
            f"batches_per_epoch={n_batches}"
        )
        print(
            f"embedding_dim={config.embedding_dim} n_layers={config.n_layers} "
            f"lr={config.lr} weight_decay={config.weight_decay} "
            f"batch_size={config.batch_size} samples_per_user={config.samples_per_user} "
            f"epochs={config.epochs} seed={config.seed}"
        )

    history: List[Dict[str, float]] = []
    best_recall, best_ndcg = -1.0, -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    K = config.top_k
    nan = float("nan")

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        total_loss = 0.0
        seen_samples = 0

        batch_iterator = sampler.iter_batches(
            config.batch_size, samples_per_user=config.samples_per_user
        )
        if verbose:
            batch_iterator = tqdm(
                batch_iterator,
                total=n_batches,
                desc=f"{display} epoch {epoch:03d}/{config.epochs}",
                leave=False,
            )

        for users_np, positives_np, negatives_np in batch_iterator:
            users = torch.as_tensor(users_np, dtype=torch.long, device=device)
            positives = torch.as_tensor(positives_np, dtype=torch.long, device=device)
            negatives = torch.as_tensor(negatives_np, dtype=torch.long, device=device)

            optimizer.zero_grad()
            u_f, p_f, n_f, u_0, p_0, n_0 = _batch_triples(
                model, model_type, adjacency, users, positives, negatives, num_users
            )
            loss = bpr_loss(
                u_f, p_f, n_f, u_0, p_0, n_0, weight_decay=config.weight_decay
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
        do_validate = (epoch % validate_every == 0) or (epoch == config.epochs)
        valid_recall, valid_ndcg = nan, nan
        if do_validate:
            model.eval()
            with torch.no_grad():
                user_embeddings, item_embeddings = final_embeddings(model, adjacency)
            valid_metrics = evaluate_ranking(
                embeddings_scorer(user_embeddings, item_embeddings),
                targets=dataset.valid,
                history=dataset.train,
                num_items=num_items,
                k=K,
                batch_size=config.eval_batch_size,
                num_users=num_users,
            )
            valid_recall = valid_metrics["recall"]
            valid_ndcg = valid_metrics["ndcg"]
        elapsed = time.perf_counter() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_recall": valid_recall,
                "valid_ndcg": valid_ndcg,
                "epoch_time_sec": elapsed,
            }
        )

        # Best model selection uses validation Recall@K (NDCG@K tie-break).
        if do_validate:
            improved = (valid_recall, valid_ndcg) > (best_recall, best_ndcg)
            if improved:
                best_recall = valid_recall
                best_ndcg = valid_ndcg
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
            if do_validate:
                print(
                    f"Epoch {epoch:03d}/{config.epochs} | train_loss {train_loss:.4f} | "
                    f"valid Recall@{K} {valid_recall:.4f} | "
                    f"valid NDCG@{K} {valid_ndcg:.4f} | "
                    f"best Recall@{K} {best_recall:.4f} (epoch {best_epoch}) | "
                    f"{elapsed:.1f}s"
                )
            else:
                print(
                    f"Epoch {epoch:03d}/{config.epochs} | train_loss {train_loss:.4f} | "
                    f"(validation skipped) | {elapsed:.1f}s"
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
    figure_paths: List = []
    if save_plots:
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
        if figure_paths:
            print("Saved figures    :")
            for path in figure_paths:
                print(f"  - {path}")

    return {
        "model_type": model_type,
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
