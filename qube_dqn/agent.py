"""Double-DQN agent.

Implements the learning algorithm used in this project:

* epsilon-greedy exploration with linear decay,
* Double-DQN targets (van Hasselt et al., 2016): the *online* network
  selects the greedy next action, the *target* network evaluates it, which
  removes the maximization bias of vanilla DQN,
* soft (Polyak) target-network updates,
* Smooth-L1 (Huber) loss with gradient clipping.

The same class is used for training (``select_action`` with exploration,
``update``) and for deployment on hardware (``act_greedy`` only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .config import DQNConfig
from .networks import make_q_network
from .replay import ReplayBuffer


class DQNAgent:
    """Double-DQN with soft target updates."""

    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig,
                 device: Optional[str] = None):
        self.cfg = cfg
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(cfg.seed)
        self.q = make_q_network(obs_dim, n_actions,
                                cfg.hidden_sizes, cfg.dueling).to(self.device)
        self.q_target = make_q_network(obs_dim, n_actions,
                                       cfg.hidden_sizes, cfg.dueling).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.rng = np.random.default_rng(cfg.seed)
        self.env_steps = 0                       # drives the epsilon schedule

    # -------------------------------------------------------------- policies
    def epsilon(self) -> float:
        """Current exploration rate (linear decay over eps_decay_steps)."""
        c = self.cfg
        frac = min(1.0, self.env_steps / c.eps_decay_steps)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> int:
        """Deterministic greedy action; the deployment-time policy."""
        t = torch.as_tensor(obs, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        return int(self.q(t).argmax(dim=1).item())

    def select_action(self, obs: np.ndarray) -> int:
        """Epsilon-greedy action for training."""
        if self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        return self.act_greedy(obs)

    # -------------------------------------------------------------- learning
    def update(self, buffer: ReplayBuffer) -> float:
        """One gradient step on a sampled minibatch; returns the TD loss."""
        c = self.cfg
        batch = buffer.sample(c.batch_size)
        obs = torch.as_tensor(batch["obs"], device=self.device)
        actions = torch.as_tensor(batch["actions"], device=self.device)
        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], device=self.device)
        dones = torch.as_tensor(batch["dones"], device=self.device)

        # Q(s, a) taken.
        q_sa = self.q(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double-DQN target: online net picks a*, target net evaluates it.
        with torch.no_grad():
            next_a = self.q(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.q_target(next_obs).gather(1, next_a).squeeze(1)
            target = rewards + c.gamma * (1.0 - dones) * next_q

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), c.max_grad_norm)
        self.optimizer.step()

        # Soft (Polyak) update of the target network.
        with torch.no_grad():
            for p_t, p in zip(self.q_target.parameters(), self.q.parameters()):
                p_t.mul_(1.0 - c.tau).add_(c.tau * p)

        return float(loss.item())

    # ---------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        """Save weights plus the metadata needed to rebuild the network."""
        torch.save({
            "q": self.q.state_dict(),
            "obs_dim": int(self.obs_dim),
            "n_actions": int(self.n_actions),
            "hidden_sizes": tuple(int(h) for h in self.cfg.hidden_sizes),
            "dueling": bool(self.cfg.dueling),
        }, path)

    @classmethod
    def load(cls, path: str | Path, cfg: DQNConfig,
             device: Optional[str] = None) -> "DQNAgent":
        """Rebuild an agent from a checkpoint (for evaluation/deployment)."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg.hidden_sizes = tuple(ckpt["hidden_sizes"])
        cfg.dueling = bool(ckpt["dueling"])
        agent = cls(int(ckpt["obs_dim"]), int(ckpt["n_actions"]), cfg, device)
        agent.q.load_state_dict(ckpt["q"])
        agent.q_target.load_state_dict(ckpt["q"])
        agent.q.eval()
        return agent
