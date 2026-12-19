"""Top-K ranking metrics shared by every algorithm in the comparison.

All metrics use **binary relevance** (an item is either a held-out target or
not) and a **full-ranking** protocol (every eligible item is ranked; no
sampled negative items):

Recall@K = |targets ∩ top-K| / |targets|

NDCG@K   = DCG@K / IDCG@K
           DCG@K  = sum_{hit at rank r <= K} 1 / log2(r + 1)
           IDCG@K = sum_{r=1..min(|targets|, K)} 1 / log2(r + 1)

The same functions are used for validation and test evaluation and for all
four algorithms (LightGCN, MF-BPR, ItemKNN, NGCF).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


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
