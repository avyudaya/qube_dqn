"""Uniform experience-replay buffer.

A fixed-capacity ring buffer storing transitions
``(obs, action, reward, next_obs, done)`` in pre-allocated NumPy arrays and
sampling uniformly at random.  Uniform replay is sufficient for this task;
prioritized replay was evaluated but gave no measurable benefit on the
balance problem (see report).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


class ReplayBuffer:
    """Fixed-size ring buffer with uniform sampling."""

    def __init__(self, capacity: int, obs_dim: int,
                 seed: int | None = None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self._idx = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, obs: np.ndarray, action: int, reward: float,
            next_obs: np.ndarray, done: bool) -> None:
        """Store one transition, overwriting the oldest when full.

        ``done`` must be True only for *real* terminations (the pendulum
        fell), not for time-limit truncations, so that bootstrapping remains
        correct for truncated episodes.
        """
        i = self._idx
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self._idx = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        """Sample a batch of transitions uniformly at random."""
        idx = self.rng.integers(0, self._size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "dones": self.dones[idx],
        }
