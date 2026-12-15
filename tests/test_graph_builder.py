"""Tests for bipartite graph construction and normalized adjacency."""

import numpy as np
import pytest
import torch

from recommendation.graph_builder import (
    build_bipartite_adjacency,
    build_interaction_matrix,
    build_normalized_adjacency,
    build_normalized_adjacency_numpy,
    normalize_adjacency,
)

# 2 users, 3 items, 4 edges
INTERACTIONS = {0: [0, 1], 1: [1, 2]}


def test_interaction_matrix_is_binary():
    matrix = build_interaction_matrix({0: [0, 1, 1]}, 2, 3)
    assert matrix.shape == (2, 3)
    assert matrix.nnz == 2
    assert np.array_equal(matrix.toarray(), [[1, 1, 0], [0, 0, 0]])


def test_bipartite_adjacency_structure():
    adjacency = build_bipartite_adjacency(INTERACTIONS, 2, 3)
    assert adjacency.shape == (5, 5)
    assert adjacency.nnz == 8  # 2 * 4 edges
    dense = adjacency.toarray()
    # No self-connections and no user-user / item-item blocks.
    assert np.all(np.diag(dense) == 0)
    assert np.all(dense[:2, :2] == 0)
    assert np.all(dense[2:, 2:] == 0)
    assert np.array_equal(dense[:2, 2:], [[1, 1, 0], [0, 1, 1]])
    assert np.array_equal(dense[2:, :2], dense[:2, 2:].T)


def test_normalized_adjacency_weights():
    adjacency = build_bipartite_adjacency(INTERACTIONS, 2, 3)
    norm = normalize_adjacency(adjacency)
    dense = norm.toarray()
    # degrees: u0=2, u1=2, i0=1, i1=2, i2=1
    assert dense[0, 2] == pytest.approx(1 / np.sqrt(2 * 1))
    assert dense[0, 3] == pytest.approx(1 / np.sqrt(2 * 2))
    assert dense[1, 3] == pytest.approx(0.5)
    assert dense[1, 4] == pytest.approx(1 / np.sqrt(2 * 1))
    assert np.allclose(dense, dense.T)
    assert np.all(np.diag(dense) == 0)

    torch_adj = build_normalized_adjacency(INTERACTIONS, 2, 3)
    assert torch_adj.is_sparse
    assert tuple(torch_adj.shape) == (5, 5)
    assert torch_adj._nnz() == 8
    assert np.allclose(torch_adj.to_dense().numpy(), dense, atol=1e-6)


def test_sparse_propagation_matches_dense():
    torch_adj = build_normalized_adjacency(INTERACTIONS, 2, 3)
    dense = build_normalized_adjacency_numpy(INTERACTIONS, 2, 3).toarray()
    x = torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4) / 10
    result = torch.sparse.mm(torch_adj, x)
    assert np.allclose(result.numpy(), dense @ x.numpy(), atol=1e-5)


def test_isolated_nodes_do_not_produce_nans():
    interactions = {0: [0]}  # user 1 and items 1, 2 are isolated
    norm = build_normalized_adjacency_numpy(interactions, 2, 3)
    assert np.all(np.isfinite(norm.toarray()))
    torch_adj = build_normalized_adjacency(interactions, 2, 3)
    out = torch.sparse.mm(torch_adj, torch.ones(5, 2))
    assert torch.all(torch.isfinite(out))


def test_invalid_ids_raise():
    with pytest.raises(ValueError):
        build_interaction_matrix({5: [0]}, 2, 3)
    with pytest.raises(ValueError):
        build_interaction_matrix({0: [9]}, 2, 3)
