"""Tests for the BPR loss with L2 regularization."""

import math

import pytest
import torch

from recommendation.loss import bpr_loss


def _triples():
    torch.manual_seed(0)
    return torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 6)


def test_bpr_loss_matches_manual_formula_without_regularization():
    user, pos, neg = _triples()
    pos_scores = (user * pos).sum(-1)
    neg_scores = (user * neg).sum(-1)
    expected = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()
    assert torch.allclose(bpr_loss(user, pos, neg), expected, atol=1e-6)


def test_bpr_loss_matches_manual_formula_with_l2_regularization():
    user, pos, neg = _triples()
    user0, pos0, neg0 = _triples()
    decay = 0.25

    pos_scores = (user * pos).sum(-1)
    neg_scores = (user * neg).sum(-1)
    ranking = -torch.log(torch.sigmoid(pos_scores - neg_scores)).mean()
    reg = 0.5 * (
        user0.norm(2).pow(2) + pos0.norm(2).pow(2) + neg0.norm(2).pow(2)
    ) / user0.size(0)

    loss = bpr_loss(user, pos, neg, user0, pos0, neg0, weight_decay=decay)
    assert torch.allclose(loss, ranking + decay * reg, atol=1e-6)


def test_bpr_loss_prefers_positive_over_negative():
    user = torch.tensor([[1.0, 0.0]])
    good = torch.tensor([[2.0, 0.0]])
    bad = torch.tensor([[-2.0, 0.0]])
    low = bpr_loss(user, good, bad)
    high = bpr_loss(user, bad, good)
    assert low < high
    assert low.item() == pytest.approx(-math.log(1 / (1 + math.exp(-4))), rel=1e-5)


def test_bpr_loss_is_numerically_stable_for_extreme_scores():
    user = torch.ones(1, 4)
    huge_pos = torch.full((1, 4), 1000.0)
    huge_neg = torch.full((1, 4), -1000.0)

    easy = bpr_loss(user, huge_pos, huge_neg)  # score difference +8000
    hard = bpr_loss(user, huge_neg, huge_pos)  # score difference -8000

    assert torch.isfinite(easy) and torch.isfinite(hard)
    assert easy.item() == pytest.approx(0.0, abs=1e-5)
    assert hard.item() == pytest.approx(8000.0, rel=1e-4)


def test_bpr_loss_requires_layer0_embeddings_for_regularization():
    user, pos, neg = _triples()
    with pytest.raises(ValueError):
        bpr_loss(user, pos, neg, weight_decay=1e-4)


def test_bpr_loss_rejects_empty_batch():
    empty = torch.empty(0, 4)
    with pytest.raises(ValueError):
        bpr_loss(empty, empty, empty)


def test_bpr_loss_gradients_flow():
    user, pos, neg = _triples()
    user.requires_grad_(True)
    pos.requires_grad_(True)
    neg.requires_grad_(True)
    loss = bpr_loss(user, pos, neg)
    loss.backward()
    assert user.grad is not None and torch.isfinite(user.grad).all()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()
    assert neg.grad is not None and torch.isfinite(neg.grad).all()
