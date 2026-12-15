"""Tests for negative sampling in BPR training."""

import numpy as np
import pytest

from recommendation.sampler import BPRSampler

INTERACTIONS = {0: [0, 1], 1: [2], 2: [0, 3]}
NUM_USERS, NUM_ITEMS = 4, 6  # user 3 has no training interactions


def _sampler(seed=0, interactions=INTERACTIONS, num_users=NUM_USERS, num_items=NUM_ITEMS):
    return BPRSampler(interactions, num_users, num_items, seed=seed)


def test_epoch_visits_every_training_user_once_with_valid_triples():
    sampler = _sampler()
    for _ in range(10):
        users, positives, negatives = sampler.sample_epoch()
        assert sorted(users.tolist()) == [0, 1, 2]  # user 3 has no history
        for user, pos, neg in zip(users.tolist(), positives.tolist(), negatives.tolist()):
            assert pos in INTERACTIONS[user]
            assert 0 <= neg < NUM_ITEMS
            assert neg not in INTERACTIONS[user]  # negatives never collide with positives


def test_sampling_is_deterministic_for_same_seed():
    first = _sampler(seed=11)
    second = _sampler(seed=11)
    for _ in range(3):
        u1, p1, n1 = first.sample_epoch()
        u2, p2, n2 = second.sample_epoch()
        assert np.array_equal(u1, u2)
        assert np.array_equal(p1, p2)
        assert np.array_equal(n1, n2)


def test_different_seeds_give_different_orders():
    first = _sampler(seed=1)
    second = _sampler(seed=2)
    u1, _, _ = first.sample_epoch()
    u2, _, _ = second.sample_epoch()
    assert not np.array_equal(u1, u2)


def test_iter_batches_covers_epoch():
    sampler = _sampler()
    batches = list(sampler.iter_batches(batch_size=2))
    assert [len(batch[0]) for batch in batches] == [2, 1]
    all_users = np.concatenate([batch[0] for batch in batches])
    assert sorted(all_users.tolist()) == [0, 1, 2]
    for users, positives, negatives in batches:
        for user, pos, neg in zip(users, positives, negatives):
            assert pos in INTERACTIONS[int(user)]
            assert neg not in INTERACTIONS[int(user)]


def test_high_degree_user_still_gets_valid_negatives():
    # User 0 has 5 of 6 items, so only item 5 is a valid negative.
    interactions = {0: [0, 1, 2, 3, 4], 1: [0]}
    sampler = BPRSampler(interactions, 2, 6, seed=3)
    for _ in range(40):
        users, positives, negatives = sampler.sample_epoch()
        for user, pos, neg in zip(users.tolist(), positives.tolist(), negatives.tolist()):
            assert pos in interactions[user]
            assert neg not in interactions[user]
            if user == 0:
                assert neg == 5


def test_user_with_all_items_cannot_sample_negative():
    with pytest.raises(ValueError, match="all 3 items"):
        BPRSampler({0: [0, 1, 2]}, 1, 3)


def test_invalid_constructor_arguments():
    with pytest.raises(ValueError):
        BPRSampler({}, 2, 5)  # no interactions
    with pytest.raises(ValueError):
        BPRSampler({0: [0]}, 1, 1)  # fewer than 2 items
    with pytest.raises(ValueError):
        BPRSampler({5: [0]}, 2, 3)  # user id out of range
    sampler = _sampler()
    with pytest.raises(ValueError):
        list(sampler.iter_batches(batch_size=0))
