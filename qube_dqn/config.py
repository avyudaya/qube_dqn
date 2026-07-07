"""Central configuration for the QUBE-Servo 3 DQN balance controller.

Every tunable quantity of the project lives in one of the three dataclasses
below so that experiments are reproducible from a single file:

* :class:`PhysicalParams` -- nominal physical parameters of the QUBE-Servo 3
  (taken from the Quanser QUBE-Servo 3 user manual / courseware).
* :class:`EnvConfig`      -- everything that defines the RL task: timing,
  action set, reward weights, termination limits, domain randomization.
* :class:`DQNConfig`      -- network and optimizer hyperparameters.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Tuple
import math


@dataclass
class PhysicalParams:
    """Nominal QUBE-Servo 3 parameters (SI units).

    Sources: Quanser QUBE-Servo 3 user manual and courseware.  The pendulum
    angle convention used throughout the *simulation* is:

        phi = 0   -> pendulum upright (inverted)
        phi = +-pi -> pendulum hanging down

    and theta is the rotary-arm angle (theta = 0 at the calibrated center).
    """

    # --- DC motor -----------------------------------------------------------
    Rm: float = 8.4        # terminal resistance [Ohm]
    kt: float = 0.042      # torque constant [N*m/A]
    km: float = 0.042      # back-EMF constant [V*s/rad]
    Jm: float = 4.0e-6     # rotor inertia [kg*m^2]

    # --- rotary arm ---------------------------------------------------------
    mr: float = 0.095      # arm mass [kg]
    Lr: float = 0.085      # arm length, pivot to pendulum pivot [m]
    br: float = 1.0e-3     # arm viscous damping [N*m*s/rad]

    # --- pendulum -----------------------------------------------------------
    mp: float = 0.024      # pendulum mass [kg]
    Lp: float = 0.129      # full pendulum length [m]
    bp: float = 5.0e-5     # pendulum viscous damping [N*m*s/rad]

    g: float = 9.81        # gravity [m/s^2]

    # --- derived inertias (computed, do not set directly) --------------------
    @property
    def lp(self) -> float:
        """Distance from pendulum pivot to its center of mass (uniform rod)."""
        return 0.5 * self.Lp

    @property
    def Jr(self) -> float:
        """Arm + rotor inertia about the vertical motor axis."""
        return self.Jm + self.mr * self.Lr ** 2 / 3.0

    @property
    def J2(self) -> float:
        """Pendulum inertia about its pivot (rod about end)."""
        return self.mp * self.Lp ** 2 / 12.0 + self.mp * self.lp ** 2


@dataclass
class EnvConfig:
    """RL task definition: timing, actions, reward, termination, sim2real."""

    # --- timing -------------------------------------------------------------
    control_hz: float = 200.0          # agent decision rate [Hz]
    sim_substeps: int = 5              # RK4 substeps per control step

    # --- discrete action set (motor voltages) --------------------------------
    actions_v: Tuple[float, ...] = (-5.0, -2.0, -0.6, 0.0, 0.6, 2.0, 5.0)
    v_max: float = 8.0                 # absolute software voltage limit

    # --- episode / termination ----------------------------------------------
    max_steps: int = 2000              # 10 s at 200 Hz
    phi_limit: float = 0.35            # |pendulum angle| that ends episode [rad] (~20 deg)
    theta_limit: float = 2.0           # |arm angle| software limit [rad] (~115 deg)

    # --- initial-state distribution (balance task: start near upright) -------
    init_phi: float = 0.15             # U(-x, x) [rad]
    init_theta: float = 0.4            # U(-x, x) [rad]
    init_phi_dot: float = 0.5          # U(-x, x) [rad/s]
    init_theta_dot: float = 0.5        # U(-x, x) [rad/s]

    # --- reward weights (all terms normalized to ~[0, 1]) --------------------
    w_phi: float = 0.50
    w_theta: float = 0.25
    w_phi_dot: float = 0.05
    w_theta_dot: float = 0.02
    w_volt: float = 0.03
    w_dvolt: float = 0.05              # penalty on action changes (chattering)
    phi_dot_scale: float = 8.0         # [rad/s] normalization
    theta_dot_scale: float = 12.0      # [rad/s] normalization

    # --- sim2real: domain randomization & sensor model ------------------------
    randomize: bool = True
    param_jitter: float = 0.10         # +-10 % on masses/lengths/damping/motor
    encoder_resolution: float = 2.0 * math.pi / 2048.0   # [rad/count]
    vel_noise_std: float = 0.05        # [rad/s] noise on derived velocities
    max_action_delay: int = 1          # random per-episode latency in {0..N} steps

    @property
    def dt(self) -> float:
        """Control period [s]."""
        return 1.0 / self.control_hz

    @property
    def n_actions(self) -> int:
        return len(self.actions_v)


@dataclass
class DQNConfig:
    """Double-DQN hyperparameters (see hyperparameter table in the report)."""

    hidden_sizes: Tuple[int, ...] = (256, 256)
    dueling: bool = True

    gamma: float = 0.995               # ~1 s effective horizon at 200 Hz
    lr: float = 3.0e-4
    batch_size: int = 128
    buffer_size: int = 200_000
    learning_starts: int = 5_000       # env steps before first gradient step
    train_freq: int = 2                # gradient step every N env steps
    tau: float = 0.005                 # soft target-network update coefficient
    max_grad_norm: float = 10.0

    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 80_000      # linear decay horizon (env steps)

    total_steps: int = 300_000
    eval_every: int = 10_000           # env steps between evaluation rounds
    eval_episodes: int = 5
    seed: int = 0


def config_dict(phys: PhysicalParams, env: EnvConfig, dqn: DQNConfig) -> dict:
    """Flatten all configs into one dict for logging / reproducibility."""
    return {"physical": asdict(phys), "env": asdict(env), "dqn": asdict(dqn)}
