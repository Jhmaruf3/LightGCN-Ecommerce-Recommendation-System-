"""Common evaluation protocol (metrics + full-ranking evaluator).

Shared by LightGCN, MF-BPR, ItemKNN and NGCF so that every algorithm is
scored with the same candidate set, history masking, metrics and code path.
"""

from .evaluator import Scorer, embeddings_scorer, evaluate_ranking
from .metrics import ndcg_at_k, recall_at_k

__all__ = [
    "Scorer",
    "embeddings_scorer",
    "evaluate_ranking",
    "ndcg_at_k",
    "recall_at_k",
]
