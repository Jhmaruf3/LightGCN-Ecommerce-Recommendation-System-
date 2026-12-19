"""Item-based k-nearest-neighbour recommendation (ItemKNN, cosine similarity).

Non-parametric baseline for the experimental comparison:

* Item-item similarities are cosine similarities computed from the **training**
  interaction matrix only (``R`` binary, users x items)::

      sim(i, j) = R[:, i] . R[:, j] / (||R[:, i]|| * ||R[:, j]||)

  Validation and test interactions are never used to build the similarity
  matrix.
* For every item only its ``K`` most similar items are kept (self-similarity
  excluded). Because the full item-item product is far too large for
  Amazon-Book, similarities are computed block-wise (rows of items at a time)
  and only the top-K neighbours per row are stored in a sparse CSR matrix.
* A user's score for a candidate item is the sum of similarities to the items
  in the user's **training** history::

      score(u, i) = sum_{j in history(u)} sim(i, j)

  i.e. ``history_matrix @ topk_similarity.T`` using sparse matrix products.
  Validation/test targets are never part of the user's history, and the
  shared evaluator additionally masks every training item of the user before
  ranking, so already-seen items are never recommended.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Union

import numpy as np
import scipy.sparse as sp
import torch

from ..graph_builder import build_interaction_matrix

DEFAULT_BLOCK_SIZE = 1024


class ItemKNN:
    """Top-K item-item cosine similarity recommender."""

    model_type = "item_knn"

    def __init__(self, k_neighbors: int = 100, similarity: str = "cosine") -> None:
        if k_neighbors < 1:
            raise ValueError("k_neighbors must be >= 1")
        if similarity != "cosine":
            raise ValueError("Only 'cosine' similarity is supported")
        self.k_neighbors = int(k_neighbors)
        self.similarity = similarity
        self.num_users = 0
        self.num_items = 0
        self.neighbors: Optional[sp.csr_matrix] = None
        self._neighbors_t: Optional[sp.csr_matrix] = None

    @property
    def fitted(self) -> bool:
        return self.neighbors is not None

    def _set_neighbors(self, neighbors: sp.csr_matrix) -> None:
        # Do NOT sort indices of ``neighbors``: each row is stored in
        # descending-similarity order (required by ``truncate``), and
        # ``sort_indices`` would reorder it by column index instead.
        neighbors = neighbors.tocsr().astype(np.float32)
        self.neighbors = neighbors
        # Transposed copy for fast ``history @ neighbors.T`` scoring.
        self._neighbors_t = neighbors.T.tocsr()
        self._neighbors_t.sort_indices()

    # ------------------------------------------------------------------
    # Fitting (training interactions only)
    # ------------------------------------------------------------------
    def fit(
        self,
        interactions: Mapping[int, Iterable[int]],
        num_users: int,
        num_items: int,
        block_size: int = DEFAULT_BLOCK_SIZE,
        verbose: bool = False,
    ) -> "ItemKNN":
        """Build the top-K item-item cosine similarity matrix.

        Args:
            interactions: Training interactions ``user_id -> item ids``. Must
                be the training split only.
            num_users: Number of users.
            num_items: Number of items.
            block_size: Number of items whose similarity row is computed at a
                time (memory control).
            verbose: Print per-block progress.
        """
        if num_users < 1 or num_items < 1:
            raise ValueError("num_users and num_items must be >= 1")
        if block_size < 1:
            raise ValueError("block_size must be >= 1")

        self.num_users = int(num_users)
        self.num_items = int(num_items)

        # Binary user x item matrix from training interactions only.
        matrix = build_interaction_matrix(interactions, self.num_users, self.num_items)
        # Item vectors as rows (num_items x num_users) with unit L2 norm.
        item_vectors = matrix.T.tocsr().astype(np.float32)
        item_vectors.sort_indices()
        squared_norms = np.asarray(item_vectors.multiply(item_vectors).sum(axis=1)).ravel()
        norms = np.sqrt(squared_norms).astype(np.float32)
        inv_norms = np.zeros_like(norms)
        nonzero = norms > 0
        inv_norms[nonzero] = 1.0 / norms[nonzero]
        row_lengths = np.diff(item_vectors.indptr)
        item_vectors.data = (item_vectors.data * np.repeat(inv_norms, row_lengths)).astype(
            np.float32
        )
        item_vectors_t = item_vectors.T.tocsr()

        indptr_parts = [np.zeros(1, dtype=np.int64)]
        indices_parts = []
        data_parts = []
        running = 0
        n_blocks = (self.num_items + block_size - 1) // block_size

        for block_index, start in enumerate(range(0, self.num_items, block_size)):
            stop = min(start + block_size, self.num_items)
            # Cosine similarities between the block's items and all items.
            block = (item_vectors[start:stop] @ item_vectors_t).tocsr()
            block.sort_indices()
            indptr, all_indices, all_data = block.indptr, block.indices, block.data

            for local_row in range(stop - start):
                row_start, row_end = indptr[local_row], indptr[local_row + 1]
                cols = all_indices[row_start:row_end]
                vals = all_data[row_start:row_end]
                global_row = start + local_row

                # Exclude the item itself and any exact zeros.
                keep = (cols != global_row) & (vals > 0)
                if not keep.all():
                    cols = cols[keep]
                    vals = vals[keep]

                n_keep = min(self.k_neighbors, cols.size)
                if n_keep < cols.size:
                    top = np.argpartition(vals, -n_keep)[-n_keep:]
                    order = top[np.argsort(vals[top])[::-1]]
                elif n_keep > 0:
                    order = np.argsort(vals)[::-1]
                else:
                    order = np.empty(0, dtype=np.int64)

                indices_parts.append(cols[order].astype(np.int64))
                data_parts.append(vals[order].astype(np.float32))
                running += n_keep
                indptr_parts.append(np.array([running], dtype=np.int64))

            if verbose and (block_index + 1) % 10 == 0:
                print(f"  ItemKNN similarity blocks {block_index + 1}/{n_blocks}")

        if data_parts:
            neighbors = sp.csr_matrix(
                (
                    np.concatenate(data_parts),
                    np.concatenate(indices_parts),
                    np.concatenate(indptr_parts),
                ),
                shape=(self.num_items, self.num_items),
                dtype=np.float32,
            )
        else:
            neighbors = sp.csr_matrix(
                (self.num_items, self.num_items), dtype=np.float32
            )
        self._set_neighbors(neighbors)
        return self

    def truncate(self, k_neighbors: int) -> "ItemKNN":
        """Return a new ItemKNN keeping only the ``k_neighbors`` nearest items.

        Rows of the stored similarity matrix are sorted by descending
        similarity, so truncation simply keeps the first ``k`` entries of each
        row. Used by tuning to evaluate several K values without recomputing
        the similarity matrix.
        """
        if not self.fitted:
            raise ValueError("ItemKNN has not been fitted yet")
        if k_neighbors < 1:
            raise ValueError("k_neighbors must be >= 1")

        new = ItemKNN(k_neighbors=k_neighbors, similarity=self.similarity)
        new.num_users = self.num_users
        new.num_items = self.num_items
        old = self.neighbors
        counts = np.minimum(old.indptr[1:] - old.indptr[:-1], int(k_neighbors)).astype(
            np.int64
        )
        new_indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        total = int(new_indptr[-1])
        if total > 0:
            starts = np.repeat(old.indptr[:-1].astype(np.int64), counts)
            offsets = np.arange(total, dtype=np.int64) - np.repeat(
                new_indptr[:-1], counts
            )
            positions = starts + offsets
            new_indices = old.indices[positions].astype(np.int64)
            new_data = old.data[positions].astype(np.float32)
        else:
            new_indices = np.empty(0, dtype=np.int64)
            new_data = np.empty(0, dtype=np.float32)
        new._set_neighbors(
            sp.csr_matrix(
                (new_data, new_indices, new_indptr),
                shape=(self.num_items, self.num_items),
                dtype=np.float32,
            )
        )
        return new

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def score_batch(
        self,
        history_matrix: sp.csr_matrix,
        user_ids,
    ) -> np.ndarray:
        """Dense ``(len(user_ids), num_items)`` scores for a batch of users.

        Args:
            history_matrix: Binary user x item CSR matrix of the user's known
                history (training interactions for validation, train+valid for
                test). Rows of users outside ``user_ids`` are ignored.
            user_ids: Iterable of user ids to score.
        """
        if not self.fitted:
            raise ValueError("ItemKNN has not been fitted yet")
        batch = history_matrix[list(user_ids)]
        scores = (batch @ self._neighbors_t).toarray()
        return scores.astype(np.float32, copy=False)

    def extra_repr(self) -> str:
        return (
            f"num_users={self.num_users}, num_items={self.num_items}, "
            f"k_neighbors={self.k_neighbors}, similarity={self.similarity!r}"
        )


def fit_item_knn(
    config=None,
    dataset=None,
    verbose: bool = True,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> Dict:
    """Fit ItemKNN on the training split, validate, and save a checkpoint.

    Uses the shared full-ranking evaluator on the validation split
    (targets = valid interactions, masked history = training interactions).
    """
    from ..config import Config
    from ..data_loader import load_processed_dataset
    from ..evaluation.evaluator import evaluate_ranking

    config = config or Config()
    dataset = dataset or load_processed_dataset(config.processed_data_dir)
    num_users, num_items = dataset.num_users, dataset.num_items

    model = ItemKNN(
        k_neighbors=config.knn_k_neighbors, similarity=config.knn_similarity
    )
    start = time.perf_counter()
    model.fit(
        dataset.train,
        num_users=num_users,
        num_items=num_items,
        block_size=block_size,
        verbose=verbose,
    )
    fit_seconds = time.perf_counter() - start

    history_matrix = build_interaction_matrix(dataset.train, num_users, num_items)
    start = time.perf_counter()
    valid_metrics = evaluate_ranking(
        item_knn_scorer(model, history_matrix),
        targets=dataset.valid,
        history=dataset.train,
        num_items=num_items,
        k=config.top_k,
        batch_size=config.eval_batch_size,
        num_users=num_users,
    )
    valid_seconds = time.perf_counter() - start

    config.saved_models_dir.mkdir(parents=True, exist_ok=True)
    config.results_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(config.results_dir / f"{config.experiment_name}_config.json")
    save_item_knn_checkpoint(
        config.checkpoint_path,
        model,
        metrics={
            "valid_recall": valid_metrics["recall"],
            "valid_ndcg": valid_metrics["ndcg"],
        },
        config=config,
    )

    if verbose:
        print(
            f"ItemKNN fitted in {fit_seconds:.1f}s | k_neighbors={model.k_neighbors} | "
            f"valid Recall@{config.top_k}: {valid_metrics['recall']:.4f} | "
            f"valid NDCG@{config.top_k}: {valid_metrics['ndcg']:.4f} "
            f"({valid_seconds:.1f}s)"
        )
        print(f"Saved checkpoint : {config.checkpoint_path}")

    return {
        "model": model,
        "best_epoch": 0,
        "best_valid_recall": float(valid_metrics["recall"]),
        "best_valid_ndcg": float(valid_metrics["ndcg"]),
        "checkpoint_path": str(config.checkpoint_path),
        "history_csv_path": None,
        "figure_paths": [],
        "num_users": num_users,
        "num_items": num_items,
        "fit_seconds": float(fit_seconds),
        "config": config.to_dict(),
    }


def item_knn_scorer(model: ItemKNN, history_matrix: sp.csr_matrix):
    """Build a :data:`recommendation.evaluation.Scorer` for an ItemKNN model."""
    if not model.fitted:
        raise ValueError("ItemKNN has not been fitted yet")

    def scorer(user_ids) -> torch.Tensor:
        return torch.from_numpy(model.score_batch(history_matrix, user_ids))

    return scorer


# ---------------------------------------------------------------------------
# Checkpoint persistence for ItemKNN
# ---------------------------------------------------------------------------
def save_item_knn_checkpoint(
    path: Union[str, Path],
    model: ItemKNN,
    metrics: Optional[Dict[str, float]] = None,
    config=None,
) -> Path:
    """Save a fitted ItemKNN model (CSR neighbour matrix + metadata)."""
    if not model.fitted:
        raise ValueError("ItemKNN model must be fitted before saving")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    neighbors = model.neighbors
    checkpoint = {
        "model_type": "item_knn",
        "k_neighbors": int(model.k_neighbors),
        "similarity": str(model.similarity),
        "num_users": int(model.num_users),
        "num_items": int(model.num_items),
        "neighbors_indptr": torch.from_numpy(neighbors.indptr.astype(np.int64)),
        "neighbors_indices": torch.from_numpy(neighbors.indices.astype(np.int64)),
        "neighbors_data": torch.from_numpy(neighbors.data.astype(np.float32)),
        "metrics": {str(key): float(value) for key, value in (metrics or {}).items()},
        "config": config.to_dict() if config is not None else None,
    }
    torch.save(checkpoint, path)
    return path


def load_item_knn_checkpoint(path: Union[str, Path]) -> Dict:
    """Load an ItemKNN checkpoint saved by :func:`save_item_knn_checkpoint`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("model_type") != "item_knn":
        raise ValueError(f"Invalid ItemKNN checkpoint: {path}")
    required = (
        "neighbors_indptr",
        "neighbors_indices",
        "neighbors_data",
        "num_users",
        "num_items",
        "k_neighbors",
    )
    for key in required:
        if key not in checkpoint:
            raise ValueError(f"Invalid checkpoint (missing '{key}'): {path}")

    num_items = int(checkpoint["num_items"])
    model = ItemKNN(
        k_neighbors=int(checkpoint["k_neighbors"]),
        similarity=str(checkpoint.get("similarity", "cosine")),
    )
    model.num_users = int(checkpoint["num_users"])
    model.num_items = num_items
    neighbors = sp.csr_matrix(
        (
            checkpoint["neighbors_data"].numpy().astype(np.float32),
            checkpoint["neighbors_indices"].numpy().astype(np.int64),
            checkpoint["neighbors_indptr"].numpy().astype(np.int64),
        ),
        shape=(num_items, num_items),
        dtype=np.float32,
    )
    model._set_neighbors(neighbors)
    return {
        "model": model,
        "model_type": "item_knn",
        "epoch": None,
        "metrics": checkpoint.get("metrics", {}),
        "config": checkpoint.get("config") or {},
        "num_users": model.num_users,
        "num_items": model.num_items,
        "embedding_dim": 0,
        "n_layers": 0,
        "path": str(path),
    }
