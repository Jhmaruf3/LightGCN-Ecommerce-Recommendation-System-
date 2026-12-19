"""Uniform negative sampling for BPR training.

For every training user one positive item is drawn uniformly from the user's
training interactions and one negative item is drawn uniformly from all items
the user has **not** interacted with. Each epoch visits every training user
exactly once in a random order, so an epoch consists of
``ceil(num_train_users / batch_size)`` mini-batches.
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, Mapping, Optional, Tuple

import numpy as np

from .graph_builder import build_interaction_matrix


class BPRSampler:
    """Samples ``(user, positive item, negative item)`` training triples."""

    def __init__(
        self,
        interactions: Mapping[int, Iterable[int]],
        num_users: int,
        num_items: int,
        seed: int = 42,
    ) -> None:
        if num_users < 1 or num_items < 1:
            raise ValueError("num_users and num_items must be >= 1")
        if num_items < 2:
            raise ValueError("At least 2 items are required to sample negatives")

        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self._rng = np.random.default_rng(seed)

        # Binary CSR interaction matrix: used both for uniform positive
        # sampling (CSR row slices) and for O(1) positive-membership tests.
        self._positive_matrix = build_interaction_matrix(
            interactions, self.num_users, self.num_items
        )
        self._indptr = self._positive_matrix.indptr
        self._indices = self._positive_matrix.indices

        users_with_history = [
            user_id
            for user_id in range(self.num_users)
            if self._indptr[user_id + 1] > self._indptr[user_id]
        ]
        if not users_with_history:
            raise ValueError("No training interactions available for sampling")
        self._users = np.asarray(users_with_history, dtype=np.int64)

        # A user that has interacted with every item has no valid negative.
        positive_counts = self._indptr[self._users + 1] - self._indptr[self._users]
        full_users = self._users[positive_counts >= self.num_items]
        if full_users.size > 0:
            raise ValueError(
                "Cannot sample negatives: user(s) "
                f"{full_users[:5].tolist()} have interacted with all {self.num_items} items"
            )

    @property
    def num_train_users(self) -> int:
        """Number of users with at least one training interaction."""
        return int(self._users.size)

    def __len__(self) -> int:
        return self.num_train_users

    # ------------------------------------------------------------------
    # Sampling primitives
    # ------------------------------------------------------------------
    def _is_positive(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Vectorized membership test: has ``user`` interacted with ``item``?"""
        return np.asarray(self._positive_matrix[users, items]).ravel() > 0

    def sample_negatives(
        self,
        users: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Sample one negative item per user, excluding their positive items.

        Uses vectorized rejection sampling with an exact fallback, so the
        result is always a valid item not present in the user's history.
        """
        rng = self._rng if rng is None else rng
        users = np.asarray(users, dtype=np.int64)
        negatives = rng.integers(0, self.num_items, size=users.size, dtype=np.int64)

        for _ in range(10):  # rejection rounds
            collided = self._is_positive(users, negatives)
            if not collided.any():
                return negatives
            negatives[collided] = rng.integers(
                0, self.num_items, size=int(collided.sum()), dtype=np.int64
            )

        # Exact fallback for the (rare) users that kept colliding.
        collided = self._is_positive(users, negatives)
        for index in np.flatnonzero(collided):
            user_id = int(users[index])
            start, end = self._indptr[user_id], self._indptr[user_id + 1]
            positive_items = set(self._indices[start:end].tolist())
            eligible = [
                item for item in range(self.num_items) if item not in positive_items
            ]
            negatives[index] = eligible[int(rng.integers(0, len(eligible)))]
        return negatives

    def sample_positives(
        self,
        users: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Sample one positive item uniformly from each user's history."""
        rng = self._rng if rng is None else rng
        users = np.asarray(users, dtype=np.int64)
        starts = self._indptr[users]
        counts = self._indptr[users + 1] - starts
        if np.any(counts <= 0):
            raise ValueError("Cannot sample a positive item for a user without history")
        offsets = rng.integers(0, counts, dtype=np.int64)
        return self._indices[starts + offsets].astype(np.int64)

    # ------------------------------------------------------------------
    # Epoch / batch generation
    # ------------------------------------------------------------------
    def sample_epoch(
        self, rng: Optional[np.random.Generator] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Shuffle users and sample positives/negatives for the whole epoch."""
        rng = self._rng if rng is None else rng
        users = self._users.copy()
        rng.shuffle(users)
        positives = self.sample_positives(users, rng)
        negatives = self.sample_negatives(users, rng)
        return users, positives, negatives

    def iter_batches(
        self,
        batch_size: int,
        rng: Optional[np.random.Generator] = None,
        samples_per_user: int = 1,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(users, positives, negatives)`` mini-batches for one epoch.

        With ``samples_per_user > 1`` the epoch performs that many passes over
        the training users (each pass reshuffles users and resamples the
        positive and negative items), so the epoch contains
        ``samples_per_user * num_train_users`` training triples. The default
        ``1`` reproduces the original one-triple-per-user schedule.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if samples_per_user < 1:
            raise ValueError("samples_per_user must be >= 1")
        if samples_per_user == 1:
            users, positives, negatives = self.sample_epoch(rng)
        else:
            parts = [self.sample_epoch(rng) for _ in range(samples_per_user)]
            users = np.concatenate([part[0] for part in parts])
            positives = np.concatenate([part[1] for part in parts])
            negatives = np.concatenate([part[2] for part in parts])
        for start in range(0, users.size, batch_size):
            stop = start + batch_size
            yield users[start:stop], positives[start:stop], negatives[start:stop]
