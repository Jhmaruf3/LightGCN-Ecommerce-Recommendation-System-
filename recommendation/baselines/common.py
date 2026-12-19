"""Shared helpers for the baseline algorithms in the experimental comparison.

The four algorithms compared on the same Amazon-Book splits are:

* ``lightgcn`` - the existing LightGCN implementation (graph model).
* ``mf_bpr``   - matrix factorization trained with pairwise BPR loss.
* ``ngcf``     - Neural Graph Collaborative Filtering (Wang et al., SIGIR 2019).
* ``item_knn`` - item-item cosine-similarity k-nearest-neighbour recommender.

LightGCN, MF-BPR and NGCF are trainable embedding models with a common
interface (``get_user_item_embeddings``), which lets the shared trainer and
the shared full-ranking evaluator treat them uniformly.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Tuple

import torch

from ..config import Config
from ..graph_builder import (
    build_normalized_adjacency,
    build_normalized_adjacency_with_self_loops,
)

#: Algorithms that are trained with (mini-batch) gradient descent.
TRAINABLE_MODELS = ("lightgcn", "mf_bpr", "ngcf")
#: All algorithms in the comparison.
ALL_MODELS = ("lightgcn", "mf_bpr", "ngcf", "item_knn")


def validate_model_type(model_type: str, allowed: Iterable[str] = ALL_MODELS) -> str:
    allowed = tuple(allowed)
    if model_type not in allowed:
        raise ValueError(f"Unknown model type {model_type!r}; expected one of {allowed}")
    return model_type


def sparse_layout_for_device(device) -> str:
    """Use CSR sparse tensors on CPU (faster) and COO on CUDA.

    Both layouts produce the same mathematical result; PyTorch's CUDA sparse
    kernels are mature for COO while CPU benefits from the CSR kernels.
    """
    if device is not None and torch.device(device).type == "cuda":
        return "coo"
    return "csr"


def build_adjacency(
    model_type: str,
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
    device=None,
) -> Optional[torch.Tensor]:
    """Build the propagation matrix for a model from **training** interactions.

    * LightGCN: ``A_hat = D^-1/2 A D^-1/2`` (no self-connections).
    * NGCF: ``D^-1/2 (A + I) D^-1/2`` (self-connections kept at every layer).
    * MF-BPR: no graph, returns ``None``.
    """
    validate_model_type(model_type)
    layout = sparse_layout_for_device(device)
    if model_type == "lightgcn":
        return build_normalized_adjacency(
            interactions, num_users, num_items, device=device, layout=layout
        )
    if model_type == "ngcf":
        return build_normalized_adjacency_with_self_loops(
            interactions, num_users, num_items, device=device, layout=layout
        )
    return None


def build_model(
    model_type: str,
    num_users: int,
    num_items: int,
    config: Config,
    adjacency: Optional[torch.Tensor] = None,
) -> torch.nn.Module:
    """Instantiate a trainable model from a :class:`Config`."""
    validate_model_type(model_type, TRAINABLE_MODELS)
    if model_type == "lightgcn":
        from ..lightgcn import LightGCN

        return LightGCN(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=config.embedding_dim,
            n_layers=config.n_layers,
            norm_adj=adjacency,
        )
    if model_type == "mf_bpr":
        from .mf_bpr import MFBPR

        return MFBPR(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=config.embedding_dim,
        )
    from .ngcf import NGCF

    return NGCF(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=config.embedding_dim,
        n_layers=config.n_layers,
        dropout=config.ngcf_dropout,
        alpha=config.ngcf_alpha,
    )


def final_embeddings(
    model: torch.nn.Module, adjacency: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Final ``(user_embeddings, item_embeddings)`` used for scoring."""
    model_type = getattr(model, "model_type", "lightgcn")
    if model_type == "mf_bpr":
        return model.get_user_item_embeddings()
    return model.get_user_item_embeddings(adjacency)


def initial_embeddings(
    model: torch.nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Layer-0 ``(user_embeddings, item_embeddings)`` used for L2 regularization."""
    model_type = getattr(model, "model_type", "lightgcn")
    if model_type == "mf_bpr":
        return model.user_embedding.weight, model.item_embedding.weight
    weight = model.embedding.weight
    return weight[: model.num_users], weight[model.num_users :]
