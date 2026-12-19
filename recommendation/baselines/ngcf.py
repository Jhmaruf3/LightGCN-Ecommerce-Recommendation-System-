"""Neural Graph Collaborative Filtering (NGCF, Wang et al., SIGIR 2019).

NGCF is implemented as its own model - it is **not** a re-parametrized
LightGCN.  Compared with LightGCN, NGCF keeps the components that LightGCN
removed:

* The normalized adjacency **includes self-connections**:
  ``P = D^-1/2 (A + I) D^-1/2`` (LightGCN uses ``A`` without self-loops).
* Every propagation layer has two learnable ``d x d`` transformation
  matrices ``W1`` and ``W2`` and a nonlinearity (LeakyReLU with slope
  ``alpha = 0.2``).  The layer update is::

      side = P @ E^(k)                                   (neighbour aggregation)
      sum_msg = side @ W1[k]                             (transformed sum message)
      bi_msg  = (E^(k) * side) @ W2[k]                   (element-wise interaction message)
      E^(k+1) = LeakyReLU(sum_msg + bi_msg)
      E^(k+1) = dropout(E^(k+1))                         (message dropout)
      E^(k+1) = E^(k+1) / ||E^(k+1)||_2                  (L2 normalisation per layer)

* Final embeddings are the **concatenation** of all layer embeddings
  ``[E^(0); E^(1); ...; E^(K)]`` of dimension ``(K + 1) * d`` - not the mean
  used by LightGCN.
* Scoring is the inner product of the concatenated user and item embeddings;
  training uses the BPR loss on sampled triples (shared ``BPRSampler``) with
  L2 regularization on the layer-0 embedding table, Adam and mini-batches
  (shared ``baselines.trainer``).

Initial embeddings are drawn from Xavier-uniform initialization as in the
NGCF reference implementation.

During training, propagation layers run under ``torch.utils.checkpoint``
(per-layer gradient checkpointing): layer activations are recomputed in the
backward pass instead of being stored, which cuts the activation memory of a
full-graph propagation by several times on CPU-only machines. The dropout RNG
state is preserved, so the model and its outputs are unchanged.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..graph_builder import build_normalized_adjacency_with_self_loops


class NGCF(nn.Module):
    """Neural Graph Collaborative Filtering model."""

    model_type = "ngcf"

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        dropout: float = 0.1,
        alpha: float = 0.2,
        norm_adj: Optional[torch.Tensor] = None,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if num_users < 1 or num_items < 1:
            raise ValueError("num_users and num_items must be >= 1")
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")
        if n_layers < 1:
            raise ValueError("NGCF requires n_layers >= 1")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if alpha < 0:
            raise ValueError("alpha must be >= 0")

        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.alpha = float(alpha)
        # Per-layer gradient checkpointing: during training, layer activations
        # are recomputed in the backward pass instead of being kept in memory.
        # Numerically identical (the RNG state is preserved for dropout) and
        # does not change the model, only its memory footprint.
        self.gradient_checkpointing = bool(gradient_checkpointing)

        # Layer-0 embedding table: users [0:n_users) then items.
        self.embedding = nn.Embedding(self.num_users + self.num_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

        # Per-layer transformation matrices for the sum and element-wise
        # interaction messages (NGCF's "W1" and "W2").
        self.weight_w1 = nn.ParameterList(
            nn.Parameter(torch.empty(self.embedding_dim, self.embedding_dim))
            for _ in range(self.n_layers)
        )
        self.weight_w2 = nn.ParameterList(
            nn.Parameter(torch.empty(self.embedding_dim, self.embedding_dim))
            for _ in range(self.n_layers)
        )
        for weight in list(self.weight_w1) + list(self.weight_w2):
            nn.init.xavier_uniform_(weight)

        self._norm_adj: Optional[torch.Tensor] = None
        if norm_adj is not None:
            self.set_adjacency(norm_adj)

    @property
    def num_nodes(self) -> int:
        """Total number of user + item nodes."""
        return self.num_users + self.num_items

    @property
    def output_dim(self) -> int:
        """Dimension of the concatenated final embeddings ``(K + 1) * d``."""
        return (self.n_layers + 1) * self.embedding_dim

    def set_adjacency(self, norm_adj: torch.Tensor) -> None:
        """Attach NGCF's normalized adjacency ``D^-1/2 (A + I) D^-1/2``."""
        self._norm_adj = norm_adj

    def _propagate_layer(
        self,
        ego: torch.Tensor,
        adj: torch.Tensor,
        weight_w1: torch.Tensor,
        weight_w2: torch.Tensor,
        training: bool,
    ) -> torch.Tensor:
        """One NGCF layer update: messages, nonlinearity, dropout, L2 norm."""
        # Neighbour aggregation over the bipartite graph (incl. self).
        side = torch.sparse.mm(adj, ego)
        # Transformed sum message.
        sum_msg = torch.matmul(side, weight_w1)
        # Element-wise interaction message between ego and its neighbours.
        bi_msg = torch.matmul(ego * side, weight_w2)
        out = F.leaky_relu(sum_msg + bi_msg, negative_slope=self.alpha)
        # Message dropout (only active in train mode).
        out = F.dropout(out, p=self.dropout, training=training)
        # L2 normalisation of each layer's embeddings.
        return F.normalize(out, p=2, dim=1)

    def propagate(
        self,
        norm_adj: Optional[torch.Tensor] = None,
        initial_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run NGCF propagation and return the concatenated embeddings.

        Args:
            norm_adj: NGCF's normalized adjacency **with self-loops**
                ``D^-1/2 (A + I) D^-1/2``. Falls back to the stored adjacency.
            initial_embeddings: Optional layer-0 embeddings (defaults to the
                learnable embedding table). Mostly useful for tests.

        Returns:
            Tensor of shape ``(num_nodes, (n_layers + 1) * embedding_dim)``.
        """
        # Concatenation of all layers: (num_nodes, (K + 1) * d).
        return torch.cat(self.propagate_layers(norm_adj, initial_embeddings), dim=1)

    def propagate_layers(
        self,
        norm_adj: Optional[torch.Tensor] = None,
        initial_embeddings: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Run NGCF propagation and return the per-layer embeddings.

        Returns ``[E^(0), E^(1), ..., E^(K)]``, each of shape
        ``(num_nodes, embedding_dim)``; concatenating them along the feature
        dimension gives :meth:`propagate`.  The trainer uses this to gather
        only the batch rows of every layer, so the full
        ``(num_nodes, (K + 1) * d)`` concatenated embedding and its gradient
        are never materialised while training on memory-constrained machines.
        """
        adj = norm_adj if norm_adj is not None else self._norm_adj
        if adj is None:
            raise ValueError(
                "NGCF requires the normalized adjacency with self-loops; "
                "pass norm_adj or call set_adjacency() first."
            )

        ego = self.embedding.weight if initial_embeddings is None else initial_embeddings
        if adj.device != ego.device:
            adj = adj.to(ego.device)

        # Gradient checkpointing only applies while training (it is pointless
        # — and would only add overhead — under torch.no_grad or in eval).
        use_checkpoint = (
            self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        )
        training = self.training

        layer_embeddings: List[torch.Tensor] = [ego]
        for layer in range(self.n_layers):
            weight_w1 = self.weight_w1[layer]
            weight_w2 = self.weight_w2[layer]
            if use_checkpoint:
                # Recompute this layer's activations during backward instead
                # of storing them; the dropout mask is preserved.
                ego = checkpoint(
                    lambda current, w1, w2: self._propagate_layer(
                        current, adj, w1, w2, training
                    ),
                    ego,
                    weight_w1,
                    weight_w2,
                    use_reentrant=False,
                )
            else:
                ego = self._propagate_layer(ego, adj, weight_w1, weight_w2, training)
            layer_embeddings.append(ego)

        return layer_embeddings

    def get_user_item_embeddings(
        self, norm_adj: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the final (user_embeddings, item_embeddings) after propagation."""
        final = self.propagate(norm_adj)
        return final[: self.num_users], final[self.num_users :]

    def score_pairs(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        norm_adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inner-product scores for aligned (user, item) index pairs."""
        user_embeddings, item_embeddings = self.get_user_item_embeddings(norm_adj)
        return (user_embeddings[users] * item_embeddings[items]).sum(dim=-1)

    def score_all_items(
        self,
        users: torch.Tensor,
        norm_adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inner-product scores of ``users`` against every item (all-ranking)."""
        user_embeddings, item_embeddings = self.get_user_item_embeddings(norm_adj)
        return user_embeddings[users] @ item_embeddings.t()

    def extra_repr(self) -> str:
        return (
            f"num_users={self.num_users}, num_items={self.num_items}, "
            f"embedding_dim={self.embedding_dim}, n_layers={self.n_layers}, "
            f"dropout={self.dropout}, alpha={self.alpha}"
        )


def train_ngcf(config=None, verbose: bool = True, **kwargs):
    """Train NGCF with the shared BPR trainer (see ``baselines.trainer``)."""
    from .trainer import train_bpr_model

    return train_bpr_model("ngcf", config, verbose=verbose, **kwargs)


__all__ = ["NGCF", "train_ngcf", "build_normalized_adjacency_with_self_loops"]
