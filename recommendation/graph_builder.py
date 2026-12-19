"""Bipartite user-item graph construction for LightGCN.

The LightGCN propagation matrix is the symmetrically normalized adjacency

    A_hat = D^(-1/2) A D^(-1/2)

of the bipartite graph with adjacency

          [  0    R ]
    A  =  [        ]
          [ R^T   0 ]

where ``R`` is the binary user-item interaction matrix built from the
**training** interactions. There are no self-connections (diagonal is zero).
"""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, Mapping

import numpy as np
import scipy.sparse as sp
import torch


def _interaction_pairs(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
):
    """Flatten an interaction mapping into validated (users, items) arrays."""
    users_of_edge = []
    items_of_edge = []
    for user_id, items in interactions.items():
        if not 0 <= user_id < num_users:
            raise ValueError(f"User id {user_id} out of range [0, {num_users})")
        items = list(items)
        for item_id in items:
            if not 0 <= item_id < num_items:
                raise ValueError(f"Item id {item_id} out of range [0, {num_items})")
        users_of_edge.extend([user_id] * len(items))
        items_of_edge.extend(items)
    return (
        np.asarray(users_of_edge, dtype=np.int64),
        np.asarray(items_of_edge, dtype=np.int64),
    )


def build_interaction_matrix(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
) -> sp.csr_matrix:
    """Build the binary user-item interaction matrix ``R`` (num_users x num_items).

    Duplicate ``(user, item)`` entries are collapsed to a single ``1``.
    """
    users, items = _interaction_pairs(interactions, num_users, num_items)
    data = np.ones(len(users), dtype=np.float32)
    matrix = sp.csr_matrix(
        (data, (users, items)),
        shape=(num_users, num_items),
        dtype=np.float32,
    )
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    matrix.sort_indices()
    return matrix


def build_bipartite_adjacency(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
) -> sp.csr_matrix:
    """Build the unnormalized bipartite adjacency matrix ``A`` (scipy CSR)."""
    interaction_matrix = build_interaction_matrix(interactions, num_users, num_items)
    adjacency = sp.bmat(
        [
            [None, interaction_matrix],
            [interaction_matrix.T.tocsr(), None],
        ],
        format="csr",
        dtype=np.float32,
    )
    adjacency.sort_indices()
    return adjacency


def normalize_adjacency(adjacency: sp.spmatrix) -> sp.csr_matrix:
    """Symmetrically normalize a sparse adjacency matrix: ``D^-1/2 A D^-1/2``.

    Nodes with degree zero keep an all-zero row/column (no NaNs).
    """
    adjacency = adjacency.tocsr().astype(np.float32)
    degree = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float64)
    inv_sqrt = np.zeros_like(degree, dtype=np.float32)
    nonzero = degree > 0
    inv_sqrt[nonzero] = (1.0 / np.sqrt(degree[nonzero])).astype(np.float32)
    scaling = sp.diags(inv_sqrt)
    normalized = (scaling @ adjacency @ scaling).tocsr()
    normalized.eliminate_zeros()
    normalized.sort_indices()
    return normalized.astype(np.float32)


def build_normalized_adjacency_numpy(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
) -> sp.csr_matrix:
    """Build ``A_hat = D^-1/2 A D^-1/2`` as a scipy CSR matrix."""
    return normalize_adjacency(
        build_bipartite_adjacency(interactions, num_users, num_items)
    )


def build_bipartite_adjacency_with_self_loops(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
) -> sp.csr_matrix:
    """Build ``A + I``: the bipartite adjacency with self-connections added."""
    adjacency = build_bipartite_adjacency(interactions, num_users, num_items)
    identity = sp.eye(adjacency.shape[0], format="csr", dtype=np.float32)
    with_loops = (adjacency + identity).tocsr()
    with_loops.sort_indices()
    return with_loops


def build_normalized_adjacency_with_self_loops_numpy(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
) -> sp.csr_matrix:
    """Symmetric normalized Laplacian with self-loops ``D^-1/2 (A + I) D^-1/2``.

    Used by NGCF, whose propagation keeps a self-connection at every layer
    (contrast LightGCN, which uses ``A`` without self-connections).
    """
    return normalize_adjacency(
        build_bipartite_adjacency_with_self_loops(interactions, num_users, num_items)
    )


def scipy_to_torch_sparse(matrix: sp.spmatrix, device=None) -> torch.Tensor:
    """Convert a scipy sparse matrix to a coalesced PyTorch sparse COO tensor."""
    coo = matrix.tocoo()
    indices = torch.from_numpy(
        np.vstack([coo.row, coo.col]).astype(np.int64)
    )
    values = torch.from_numpy(coo.data.astype(np.float32))
    tensor = torch.sparse_coo_tensor(
        indices,
        values,
        size=coo.shape,
        dtype=torch.float32,
        device=device,
        check_invariants=False,
    )
    return tensor.coalesce()


def scipy_to_torch_sparse_csr(matrix: sp.spmatrix, device=None) -> torch.Tensor:
    """Convert a scipy sparse matrix to a PyTorch sparse CSR tensor.

    On CPU, ``torch.sparse.mm`` with a CSR tensor is noticeably faster than
    with a COO tensor for the large bipartite graphs of Amazon-Book, while
    the mathematical result (and gradients) are identical.
    """
    matrix = matrix.tocsr().astype(np.float32)
    matrix.sort_indices()
    crow = torch.from_numpy(matrix.indptr.astype(np.int64))
    col = torch.from_numpy(matrix.indices.astype(np.int64))
    values = torch.from_numpy(matrix.data.astype(np.float32))
    if device is not None:
        crow = crow.to(device)
        col = col.to(device)
        values = values.to(device)
    with warnings.catch_warnings():
        # PyTorch marks sparse CSR tensors as beta and warns on construction.
        warnings.simplefilter("ignore", UserWarning)
        tensor = torch.sparse_csr_tensor(
            crow,
            col,
            values,
            size=matrix.shape,
            dtype=torch.float32,
            device=device,
        )
    return tensor


def _normalized_to_torch(normalized: sp.csr_matrix, device=None, layout: str = "coo") -> torch.Tensor:
    if layout == "coo":
        return scipy_to_torch_sparse(normalized, device=device)
    if layout == "csr":
        return scipy_to_torch_sparse_csr(normalized, device=device)
    raise ValueError("layout must be 'coo' or 'csr'")


def build_normalized_adjacency(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
    device=None,
    *,
    layout: str = "coo",
) -> torch.Tensor:
    """Build ``A_hat`` directly as a PyTorch sparse tensor for propagation.

    ``layout`` selects the sparse storage: ``"coo"`` (default, the original
    behaviour) or ``"csr"`` (faster CPU sparse matrix multiplication; the
    result is numerically equivalent).
    """
    normalized = build_normalized_adjacency_numpy(interactions, num_users, num_items)
    return _normalized_to_torch(normalized, device=device, layout=layout)


def build_normalized_adjacency_with_self_loops(
    interactions: Mapping[int, Iterable[int]],
    num_users: int,
    num_items: int,
    device=None,
    *,
    layout: str = "coo",
) -> torch.Tensor:
    """Build NGCF's normalized adjacency ``D^-1/2 (A + I) D^-1/2`` as a tensor."""
    normalized = build_normalized_adjacency_with_self_loops_numpy(
        interactions, num_users, num_items
    )
    return _normalized_to_torch(normalized, device=device, layout=layout)
