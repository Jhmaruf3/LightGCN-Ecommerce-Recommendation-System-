"""Bayesian Personalized Ranking (BPR) loss with L2 regularization.

For a training triple ``(u, i, j)`` (user, positive item, negative item)::

    L = -log(sigmoid(score(u, i) - score(u, j))) + lambda * ||E^(0)||^2

``torch.nn.functional.logsigmoid`` is used instead of ``log(sigmoid(.))`` to
avoid numerical problems for strongly negative score differences.

The regularization term follows the LightGCN reference implementation: the
squared L2 norm of the **layer-0** embeddings of the sampled users, positive
and negative items, averaged over the batch and scaled by ``0.5 * lambda``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def bpr_loss(
    user_emb: torch.Tensor,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    user_emb0: Optional[torch.Tensor] = None,
    pos_emb0: Optional[torch.Tensor] = None,
    neg_emb0: Optional[torch.Tensor] = None,
    weight_decay: float = 0.0,
) -> torch.Tensor:
    """Compute the BPR loss for a batch of triples.

    Args:
        user_emb: Final user embeddings, shape ``(B, D)``.
        pos_emb: Final positive item embeddings, shape ``(B, D)``.
        neg_emb: Final negative item embeddings, shape ``(B, D)``.
        user_emb0: Layer-0 user embeddings (for L2 regularization), ``(B, D)``.
        pos_emb0: Layer-0 positive item embeddings, ``(B, D)``.
        neg_emb0: Layer-0 negative item embeddings, ``(B, D)``.
        weight_decay: L2 regularization coefficient ``lambda``.

    Returns:
        Scalar loss tensor.
    """
    if user_emb.numel() == 0:
        raise ValueError("bpr_loss received an empty batch")

    pos_scores = (user_emb * pos_emb).sum(dim=-1)
    neg_scores = (user_emb * neg_emb).sum(dim=-1)

    # Stable form of -log(sigmoid(pos_score - neg_score)).
    ranking_loss = -F.logsigmoid(pos_scores - neg_scores).mean()

    if weight_decay == 0.0:
        return ranking_loss

    if user_emb0 is None or pos_emb0 is None or neg_emb0 is None:
        raise ValueError(
            "Layer-0 embeddings (user_emb0, pos_emb0, neg_emb0) are required "
            "when weight_decay > 0"
        )

    batch_size = user_emb0.size(0)
    regularization = (
        0.5
        * (
            user_emb0.norm(2).pow(2)
            + pos_emb0.norm(2).pow(2)
            + neg_emb0.norm(2).pow(2)
        )
        / batch_size
    )
    return ranking_loss + weight_decay * regularization
