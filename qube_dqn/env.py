"""Gymnasium environment for the QUBE-Servo 3 balance task.

Task
----
Keep the pendulum upright (phi = 0) while keeping the rotary arm near its
center (theta = 0).  Episodes start close to the upright equilibrium (on
hardware, a separate energy-based swing-up brings the pendulum into this
region before the DQN takes over).

Observation (5-dimensional, all roughly in [-1, 1]):

    [ theta / theta_limit,
      phi / phi_limit,
      theta_dot / theta_dot_scale,
      phi_dot / phi_dot_scale,
      V_prev / max|action| ]

Action: index into a fixed set of motor voltages (``EnvConfig.actions_v``).

Reward: an "alive" bonus of +1 per step minus small quadratic penalties on
angles, velocities, voltage magnitude and voltage *changes* (to discourage
chattering), and a terminal penalty when the pendulum falls or the arm hits
its software limit.

Sim-to-real measures
--------------------
* per-episode randomization of physical parameters (+-``param_jitter``),
* encoder quantization identical to the real 2048-count encoders,
* Gaussian noise on the derived angular velocities,
* a random 0..``max_action_delay``-step actuation latency per episode.
"""

from __future__ import annotations

from typing import Optional, Tuple
import dataclasses

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import PhysicalParams, EnvConfig
from .dynamics import FurutaDynamics


class QubeBalanceEnv(gym.Env):
    """Balance-only environment for the rotary inverted pendulum."""

    metadata = {"render_modes": []}

    def __init__(self,
                 phys: Optional[PhysicalParams] = None,
                 cfg: Optional[EnvConfig] = None,
                 seed: Optional[int] = None):
        super().__init__()
        self.phys_nominal = phys or PhysicalParams()
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(seed)

        n = self.cfg.n_actions
        self.action_space = spaces.Discrete(n)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(5,), dtype=np.float32)

        self._abs_v = max(abs(v) for v in self.cfg.actions_v)
        self._dyn: FurutaDynamics = FurutaDynamics(self.phys_nominal)
        self._x = np.zeros(4)          # true state [theta, phi, theta_dot, phi_dot]
        self._v_prev = 0.0
        self._delay_queue: list = []
        self._steps = 0

    # ----------------------------------------------------------------- helpers
    def _randomized_params(self) -> PhysicalParams:
        """Return a copy of the nominal parameters with +-jitter applied."""
        j = self.cfg.param_jitter
        if not self.cfg.randomize or j <= 0.0:
            return self.phys_nominal
        p = dataclasses.asdict(self.phys_nominal)
        for key in ("Rm", "kt", "km", "mr", "Lr", "br", "mp", "Lp", "bp"):
            p[key] *= 1.0 + self.rng.uniform(-j, j)
        return PhysicalParams(**p)

    def _observe(self) -> np.ndarray:
        """Sensor model: quantized angles + noisy velocities, normalized."""
        c = self.cfg
        theta, phi, theta_dot, phi_dot = self._x
        q = c.encoder_resolution
        theta_m = np.round(theta / q) * q
        phi_m = np.round(phi / q) * q
        theta_dot_m = theta_dot + self.rng.normal(0.0, c.vel_noise_std)
        phi_dot_m = phi_dot + self.rng.normal(0.0, c.vel_noise_std)
        return np.array([theta_m / c.theta_limit,
                         phi_m / c.phi_limit,
                         theta_dot_m / c.theta_dot_scale,
                         phi_dot_m / c.phi_dot_scale,
                         self._v_prev / self._abs_v], dtype=np.float32)

    def _reward(self, voltage: float) -> float:
        c = self.cfg
        theta, phi, theta_dot, phi_dot = self._x
        r = 1.0
        r -= c.w_phi * (phi / c.phi_limit) ** 2
        r -= c.w_theta * (theta / c.theta_limit) ** 2
        r -= c.w_phi_dot * (phi_dot / c.phi_dot_scale) ** 2
        r -= c.w_theta_dot * (theta_dot / c.theta_dot_scale) ** 2
        r -= c.w_volt * (voltage / self._abs_v) ** 2
        r -= c.w_dvolt * ((voltage - self._v_prev) / (2.0 * self._abs_v)) ** 2
        return float(r)

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg

        self._dyn = FurutaDynamics(self._randomized_params())
        self._x = np.array([
            self.rng.uniform(-c.init_theta, c.init_theta),
            self.rng.uniform(-c.init_phi, c.init_phi),
            self.rng.uniform(-c.init_theta_dot, c.init_theta_dot),
            self.rng.uniform(-c.init_phi_dot, c.init_phi_dot),
        ])
        self._v_prev = 0.0
        self._steps = 0

        # Random constant actuation latency for this episode (sim2real).
        delay = int(self.rng.integers(0, c.max_action_delay + 1))
        self._delay_queue = [0.0] * delay

        return self._observe(), {}

    def step(self, action: int):
        c = self.cfg
        v_cmd = float(np.clip(c.actions_v[int(action)], -c.v_max, c.v_max))

        # Actuation latency: the voltage applied now was commanded earlier.
        self._delay_queue.append(v_cmd)
        v_applied = self._delay_queue.pop(0)

        self._x = self._dyn.step(self._x, v_applied, c.dt, c.sim_substeps)
        self._steps += 1

        reward = self._reward(v_applied)
        self._v_prev = v_applied

        theta, phi = self._x[0], self._x[1]
        fell = abs(phi) > c.phi_limit or abs(theta) > c.theta_limit
        if fell:
            reward -= 5.0                       # terminal penalty
        truncated = self._steps >= c.max_steps

        return self._observe(), reward, bool(fell), bool(truncated), {
            "theta": theta, "phi": phi, "voltage": v_applied,
        }
