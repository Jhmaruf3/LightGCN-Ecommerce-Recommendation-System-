"""Common full-ranking evaluator shared by all recommendation algorithms.

Every algorithm is evaluated through :func:`evaluate_ranking` with the exact
same protocol:

* **Full ranking** over all ``num_items`` candidates (no sampled negative
  items). The algorithm supplies a ``scorer`` callable that receives a batch
  of user ids and returns a dense ``(batch, num_items)`` score tensor.
* **History masking**: the user's known history (training interactions for
  validation; training + validation interactions for test) is set to ``-inf``
  before ranking, so already-interacted items can never be recommended.
* Only users with at least one held-out target contribute to the metrics.
* Users are processed in batches to keep memory bounded.
* Items are ranked by descending score and Recall@K / NDCG@K are computed
  with the shared metric functions from :mod:`recommendation.evaluation.metrics`.

The same evaluator is used by LightGCN (existing ``recommendation.evaluate``),
MF-BPR, ItemKNN and NGCF, which makes their numbers directly comparable.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, Mapping, Optional, Sequence

import torch

from .metrics import ndcg_at_k, recall_at_k

#: A scorer receives a batch of user ids and returns a fresh dense score
#: tensor of shape ``(len(user_ids), num_items)``. The tensor may live on any
#: device; it is modified in place (history masking), so it must not be a
#: cached/shared tensor.
Scorer = Callable[[Sequence[int]], torch.Tensor]


@torch.no_grad()
def evaluate_ranking(
    scorer: Scorer,
    targets: Mapping[int, Iterable[int]],
    history: Mapping[int, Iterable[int]],
    num_items: int,
    k: int = 20,
    batch_size: int = 512,
    num_users: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate any recommender with full-ranking Recall@K / NDCG@K.

    Args:
        scorer: Callable returning ``(batch, num_items)`` scores for a batch
            of users. See :data:`Scorer`.
        targets: ``user_id -> held-out item ids`` to rank (validation or test).
        history: ``user_id -> known interacted item ids``; excluded from the
            candidate set for that user.
        num_items: Number of items in the catalogue.
        k: Cut-off for Recall@K / NDCG@K.
        batch_size: Number of users scored at once (memory control).
        num_users: Optional upper bound on valid user ids.

    Returns:
        Dictionary with ``recall``, ``ndcg``, ``k`` and ``n_users``.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if num_items < 1:
        raise ValueError("num_items must be >= 1")

    # Only users with at least one held-out target contribute to the metrics.
    eval_users = sorted(
        user_id
        for user_id, items in targets.items()
        if items and user_id >= 0 and (num_users is None or user_id < num_users)
    )
    if not eval_users:
        return {"recall": 0.0, "ndcg": 0.0, "k": int(k), "n_users": 0}

    top_k = min(int(k), int(num_items))
    target_sets = {user_id: set(int(i) for i in targets[user_id]) for user_id in eval_users}

    # Pre-compute the masked (history) item ids per evaluated user.
    history_lists: Dict[int, list] = {}
    for user_id in eval_users:
        seen = history.get(user_id) if history else None
        if seen:
            masked = [int(item) for item in dict.fromkeys(seen) if 0 <= int(item) < num_items]
            if masked:
                history_lists[user_id] = masked

    total_recall = 0.0
    total_ndcg = 0.0
    n_evaluated = 0

    for start in range(0, len(eval_users), batch_size):
        batch_users = eval_users[start : start + batch_size]

        scores = scorer(batch_users)
        if not torch.is_tensor(scores):
            scores = torch.as_tensor(scores)
        scores = scores.float()

        # Mask items already seen by each user before ranking (-inf).
        mask_rows = []
        mask_cols = []
        for row, user_id in enumerate(batch_users):
            seen = history_lists.get(user_id)
            if seen:
                mask_rows.extend([row] * len(seen))
                mask_cols.extend(seen)
        if mask_rows:
            row_index = torch.as_tensor(mask_rows, dtype=torch.long, device=scores.device)
            col_index = torch.as_tensor(mask_cols, dtype=torch.long, device=scores.device)
            scores[row_index, col_index] = float("-inf")

        topk_indices = torch.topk(scores, k=top_k, dim=1).indices.cpu().tolist()

        for row, user_id in enumerate(batch_users):
            ranked = topk_indices[row]
            target_items = target_sets[user_id]
            total_recall += recall_at_k(ranked, target_items, top_k)
            total_ndcg += ndcg_at_k(ranked, target_items, top_k)
            n_evaluated += 1

    return {
        "recall": total_recall / n_evaluated,
        "ndcg": total_ndcg / n_evaluated,
        "k": int(k),
        "n_users": int(n_evaluated),
    }


def embeddings_scorer(
    user_embeddings: torch.Tensor, item_embeddings: torch.Tensor
) -> Scorer:
    """Build a scorer from final user/item embedding matrices (inner product).

    Used by every embedding-based model (LightGCN, MF-BPR, NGCF): for a
    batch of users the complete score matrix is one matrix product
    ``user_embeddings[batch] @ item_embeddings.T``.
    """
    device = user_embeddings.device
    item_embeddings_t = item_embeddings.t().contiguous()

    def scorer(user_ids: Sequence[int]) -> torch.Tensor:
        index = torch.as_tensor(list(user_ids), dtype=torch.long, device=device)
        return user_embeddings[index] @ item_embeddings_t

    return scorer
