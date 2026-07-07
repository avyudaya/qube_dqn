"""Q-network architectures for the DQN agent.

Two variants are provided, selected via ``DQNConfig.dueling``:

* a plain multi-layer perceptron mapping observation -> Q(s, a) for each
  discrete action, and
* a dueling network (Wang et al., 2016) that decomposes Q into a scalar
  state value V(s) and mean-centered advantages A(s, a).  The dueling
  decomposition helps in this task because in most states near upright the
  *value* dominates and many actions are near-equivalent.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _mlp(sizes: Sequence[int]) -> nn.Sequential:
    """ReLU MLP with the given layer sizes (no activation after last layer)."""
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Plain MLP Q-network: obs -> Q-values for every discrete action."""

    def __init__(self, obs_dim: int, n_actions: int,
                 hidden_sizes: Sequence[int] = (256, 256)):
        super().__init__()
        self.net = _mlp([obs_dim, *hidden_sizes, n_actions])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class DuelingQNetwork(nn.Module):
    """Dueling Q-network: Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)."""

    def __init__(self, obs_dim: int, n_actions: int,
                 hidden_sizes: Sequence[int] = (256, 256)):
        super().__init__()
        self.trunk = _mlp([obs_dim, *hidden_sizes])
        self.trunk.append(nn.ReLU())            # activation after last trunk layer
        feat = hidden_sizes[-1]
        self.value_head = nn.Linear(feat, 1)
        self.adv_head = nn.Linear(feat, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs)
        v = self.value_head(h)                   # (B, 1)
        a = self.adv_head(h)                     # (B, n_actions)
        return v + a - a.mean(dim=1, keepdim=True)


def make_q_network(obs_dim: int, n_actions: int,
                   hidden_sizes: Sequence[int], dueling: bool) -> nn.Module:
    """Factory used by the agent (keeps train/deploy code identical)."""
    cls = DuelingQNetwork if dueling else QNetwork
    return cls(obs_dim, n_actions, hidden_sizes)
