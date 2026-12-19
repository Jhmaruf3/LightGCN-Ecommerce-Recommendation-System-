"""Tests for the LightGCN model and its propagation behaviour."""

import pytest
import torch
import torch.nn as nn

from recommendation.graph_builder import build_normalized_adjacency
from recommendation.lightgcn import LightGCN

INTERACTIONS = {0: [0, 1], 1: [1, 2]}
NUM_USERS, NUM_ITEMS = 2, 3
ADJ = build_normalized_adjacency(INTERACTIONS, NUM_USERS, NUM_ITEMS)


def _model(**overrides):
    kwargs = dict(num_users=NUM_USERS, num_items=NUM_ITEMS, embedding_dim=4, n_layers=3)
    kwargs.update(overrides)
    return LightGCN(**kwargs)


def _fixed_embeddings(model):
    with torch.no_grad():
        values = torch.arange(
            model.num_nodes * model.embedding_dim, dtype=torch.float32
        ).reshape(model.num_nodes, model.embedding_dim)
        model.embedding.weight.copy_(values / 10.0)
    return model.embedding.weight.detach().clone()


def test_only_learnable_embeddings_no_transformations_no_activations():
    model = _model()
    params = list(model.named_parameters())
    assert [name for name, _ in params] == ["embedding.weight"]
    assert params[0][1].shape == (NUM_USERS + NUM_ITEMS, 4)

    for module in model.modules():
        assert not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Bilinear))
        assert not isinstance(
            module, (nn.ReLU, nn.LeakyReLU, nn.Sigmoid, nn.Tanh, nn.ELU, nn.GELU)
        )


def test_propagation_matches_manual_computation():
    model = _model(n_layers=3)
    e0 = _fixed_embeddings(model)

    final = model.propagate(ADJ)

    layers = [e0]
    for _ in range(3):
        layers.append(torch.sparse.mm(ADJ, layers[-1]))
    expected = torch.stack(layers, dim=1).mean(dim=1)
    assert torch.allclose(final, expected, atol=1e-6)


def test_propagation_gradient_matches_stacked_mean():
    # ``propagate`` accumulates the layer sum incrementally (no stacked
    # (num_nodes, K + 1, d) intermediate); forward and backward must still
    # equal the stacked-mean formulation.
    torch.manual_seed(0)
    model = _model(n_layers=3)
    _fixed_embeddings(model)
    target = torch.randn(model.num_nodes, model.embedding_dim)

    ((model.propagate(ADJ) - target) ** 2).sum().backward()
    incremental_grad = model.embedding.weight.grad.clone()

    model.zero_grad()
    layers = [model.embedding.weight]
    for _ in range(3):
        layers.append(torch.sparse.mm(ADJ, layers[-1]))
    expected = torch.stack(layers, dim=1).mean(dim=1)
    ((expected - target) ** 2).sum().backward()

    assert torch.allclose(incremental_grad, model.embedding.weight.grad, atol=1e-5)


def test_uniform_layer_combination():
    model = _model(n_layers=1)
    e0 = _fixed_embeddings(model)
    expected = (e0 + torch.sparse.mm(ADJ, e0)) / 2
    assert torch.allclose(model.propagate(ADJ), expected, atol=1e-6)


def test_zero_layers_returns_layer0_embeddings():
    model = _model(n_layers=0)
    e0 = _fixed_embeddings(model)
    assert torch.allclose(model.propagate(ADJ), e0)


def test_no_self_connections():
    # Single user + single item: A_hat = [[0, 1], [1, 0]].
    adj = build_normalized_adjacency({0: [0]}, 1, 1)
    model = LightGCN(1, 1, embedding_dim=1, n_layers=1)
    with torch.no_grad():
        model.embedding.weight.copy_(torch.tensor([[1.0], [2.0]]))

    final = model.propagate(adj)

    # mean([1, 2], [2, 1]) = [1.5, 1.5]; self-connections would change this.
    assert torch.allclose(final, torch.tensor([[1.5], [1.5]]), atol=1e-6)


def test_get_user_item_embeddings_split():
    model = _model()
    _fixed_embeddings(model)
    user_emb, item_emb = model.get_user_item_embeddings(ADJ)
    final = model.propagate(ADJ)
    assert user_emb.shape == (NUM_USERS, 4)
    assert item_emb.shape == (NUM_ITEMS, 4)
    assert torch.allclose(user_emb, final[:NUM_USERS])
    assert torch.allclose(item_emb, final[NUM_USERS:])


def test_score_pairs_and_score_all_items():
    model = _model()
    _fixed_embeddings(model)
    users = torch.tensor([0, 1, 0])
    items = torch.tensor([2, 0, 1])
    user_emb, item_emb = model.get_user_item_embeddings(ADJ)

    expected_pairs = (user_emb[users] * item_emb[items]).sum(-1)
    assert torch.allclose(model.score_pairs(users, items, ADJ), expected_pairs, atol=1e-5)

    all_scores = model.score_all_items(torch.tensor([0, 1]), ADJ)
    assert all_scores.shape == (2, NUM_ITEMS)
    assert torch.allclose(all_scores, user_emb @ item_emb.t(), atol=1e-5)


def test_propagate_requires_adjacency_and_valid_constructor_arguments():
    model = _model()
    with pytest.raises(ValueError):
        model.propagate()
    with pytest.raises(ValueError):
        LightGCN(0, 3)
    with pytest.raises(ValueError):
        LightGCN(2, 0)
    with pytest.raises(ValueError):
        LightGCN(2, 3, embedding_dim=0)
    with pytest.raises(ValueError):
        LightGCN(2, 3, n_layers=-1)
