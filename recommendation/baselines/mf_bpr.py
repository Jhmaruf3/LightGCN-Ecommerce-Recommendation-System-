"""Matrix Factorization trained with Bayesian Personalized Ranking (MF-BPR).

Baseline for the experimental comparison (Rendle et al., UAI 2009 for BPR):

* One learnable embedding vector per user and per item.
* Score ``s(u, i) = <e_u, e_i>`` (inner product).
* Pairwise BPR loss on sampled triples ``(u, i, j)``::

      L = -log(sigmoid(s(u, i) - s(u, j))) + lambda * ||e^(0)||^2

  with a negative item ``j`` sampled uniformly from the items the user has
  not interacted with in the training data (``BPRSampler``).
* Adam optimizer, mini-batch updates, L2 regularization on the embeddings,
  best checkpoint selected on validation Recall@20 / NDCG@20.

Unlike LightGCN there is no user-item graph and no propagation: the final
embeddings are the learned embedding tables themselves.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class MFBPR(nn.Module):
    """Matrix factorization model with separate user and item embeddings."""

    model_type = "mf_bpr"

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        if num_users < 1 or num_items < 1:
            raise ValueError("num_users and num_items must be >= 1")
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")

        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        # No graph propagation layers (kept so checkpoints/history share the
        # same schema as the graph models).
        self.n_layers = 0

        self.user_embedding = nn.Embedding(self.num_users, self.embedding_dim)
        self.item_embedding = nn.Embedding(self.num_items, self.embedding_dim)
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.1)

    def get_user_item_embeddings(
        self, norm_adj: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the final ``(user_embeddings, item_embeddings)`` tables."""
        return self.user_embedding.weight, self.item_embedding.weight

    def get_initial_embeddings(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Layer-0 embeddings (identical to the final embeddings)."""
        return self.user_embedding.weight, self.item_embedding.weight

    def score_pairs(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        norm_adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inner-product scores for aligned ``(user, item)`` index pairs."""
        return (
            self.user_embedding.weight[users] * self.item_embedding.weight[items]
        ).sum(dim=-1)

    def score_all_items(
        self,
        users: torch.Tensor,
        norm_adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inner-product scores of ``users`` against every item (all-ranking)."""
        return self.user_embedding.weight[users] @ self.item_embedding.weight.t()

    def extra_repr(self) -> str:
        return (
            f"num_users={self.num_users}, num_items={self.num_items}, "
            f"embedding_dim={self.embedding_dim}"
        )


def train_mf_bpr(config=None, verbose: bool = True, **kwargs):
    """Train MF-BPR with the shared BPR trainer (see ``baselines.trainer``)."""
    from .trainer import train_bpr_model

    return train_bpr_model("mf_bpr", config, verbose=verbose, **kwargs)
