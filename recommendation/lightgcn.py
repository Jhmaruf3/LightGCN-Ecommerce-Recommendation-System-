"""LightGCN model (He et al., SIGIR 2020, "LightGCN: Simplifying and Powering
Graph Convolution Network for Recommendation").

Implementation follows the paper exactly:

* Learnable layer-0 embeddings ``E^(0)`` for users and items.
* Layer-wise propagation ``E^(k+1) = A_hat @ E^(k)`` where
  ``A_hat = D^-1/2 A D^-1/2`` is the normalized bipartite adjacency.
* No feature transformation matrices, no nonlinear activations and no
  self-connections.
* Final embedding = uniformly weighted sum (mean) of ``E^(0) .. E^(K)``.
* Recommendation score = inner product of the final user and item embeddings.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class LightGCN(nn.Module):
    """Light Graph Convolution Network for implicit-feedback recommendation."""

    model_type = "lightgcn"

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        norm_adj: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if num_users < 1 or num_items < 1:
            raise ValueError("num_users and num_items must be >= 1")
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be >= 1")
        if n_layers < 0:
            raise ValueError("n_layers must be >= 0")

        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.embedding_dim = int(embedding_dim)
        self.n_layers = int(n_layers)

        # Single learnable embedding table at layer zero: users [0:n_users)
        # followed by items [n_users:n_users+n_items).
        self.embedding = nn.Embedding(self.num_users + self.num_items, self.embedding_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)

        # Optional stored adjacency so callers do not have to pass it each time.
        self._norm_adj: Optional[torch.Tensor] = None
        if norm_adj is not None:
            self.set_adjacency(norm_adj)

    @property
    def num_nodes(self) -> int:
        """Total number of user + item nodes."""
        return self.num_users + self.num_items

    def set_adjacency(self, norm_adj: torch.Tensor) -> None:
        """Attach the normalized adjacency matrix used for propagation."""
        self._norm_adj = norm_adj

    def propagate(
        self,
        norm_adj: Optional[torch.Tensor] = None,
        initial_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Graph propagation and uniform layer combination.

        Args:
            norm_adj: Normalized sparse adjacency ``A_hat``. Falls back to the
                adjacency stored with :meth:`set_adjacency`.
            initial_embeddings: Optional layer-0 embeddings (defaults to the
                learnable embedding table). Mostly useful for tests.

        Returns:
            Combined embeddings of shape ``(num_nodes, embedding_dim)``.
        """
        adj = norm_adj if norm_adj is not None else self._norm_adj
        if adj is None:
            raise ValueError(
                "A normalized adjacency matrix is required for propagation; "
                "pass norm_adj or call set_adjacency() first."
            )

        ego = self.embedding.weight if initial_embeddings is None else initial_embeddings
        if adj.device != ego.device:
            adj = adj.to(ego.device)

        # Uniform combination of all layers (no learnable layer weights).
        # E^(0) followed by E^(1) .. E^(K), accumulated incrementally.  This
        # is the same mean as ``torch.stack(layers, dim=1).mean(dim=1)`` but
        # never materialises the (num_nodes, K + 1, d) stacked tensor (or its
        # gradient), which on the full Amazon-Book graph is ~300 MB and does
        # not fit in the memory available on a CPU-only machine.
        total = ego
        for _ in range(self.n_layers):
            ego = torch.sparse.mm(adj, ego)
            total = total + ego
        return total / (self.n_layers + 1)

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
            f"embedding_dim={self.embedding_dim}, n_layers={self.n_layers}"
        )
