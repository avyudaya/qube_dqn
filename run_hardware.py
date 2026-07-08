#!/usr/bin/env python3
"""Deploy the trained DQN balance controller on the real QUBE-Servo 3.

Modes (always start with ``--mode test``, per the lab safety rules):

    python run_hardware.py --mode test
        Low-risk hardware check: reads encoders for a few seconds while you
        move the pendulum by hand, then applies a brief +-1 V pulse to
        verify the motor sign convention.  No balancing.

    python run_hardware.py --mode balance --checkpoint runs/<run>/best_model.pt
        Energy-based swing-up brings the pendulum near upright, then the
        DQN policy takes over and balances.  If the pendulum leaves the
        catch region the controller falls back to swing-up automatically.

    python run_hardware.py --mode manual --checkpoint runs/<run>/best_model.pt
        No swing-up: raise the pendulum close to upright *by hand*, step
        away, and the DQN engages once it is inside the catch region.
        Recommended for the first live test of a new checkpoint.

Safety
------
* Motor voltage hard-clamped (default 8 V, the QUBE-Servo 3 nominal limit;
  swing-up uses at most ``--swingup-voltage``, default 2.5 V).
* Arm software limit +-115 deg: motor is cut immediately if exceeded.
* Ctrl+C or any exception zeroes the motor and disables the amplifier.
* ``--duration`` bounds the total run time (default 30 s).

Every run writes a timestamped CSV log (state + voltage per control step)
into ``hw_logs/`` for the report plots.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from qube_dqn.config import PhysicalParams, EnvConfig, DQNConfig
from qube_dqn.agent import DQNAgent
from qube_dqn.hardware import QubeServo3, RateTimer, SafetyLimitError

# The DQN engages when the pendulum is inside this region around upright.
CATCH_PHI = math.radians(12.0)      # [rad]
CATCH_PHI_DOT = 12.0                # [rad/s]


class SwingUpController:
    """Energy-based swing-up (Astrom & Furuta, 2000).

    Regulates the pendulum energy E = 0.5*J2*phi_dot^2 + mp*g*lp*(cos(phi)-1)
    toward a reference slightly *above* the upright energy by accelerating
    the pivot in the direction  sign(phi_dot * cos(phi)).  The reference
    margin and the high gain (the law saturates at ``max_v`` over most of
    the swing, per the original paper) make the pump robust to friction and
    to velocity-estimate noise; the DQN handles the catch.
    """

    def __init__(self, phys: PhysicalParams, max_v: float = 2.5,
                 gain: float = 250.0, sign: float = 1.0,
                 energy_margin: float = 0.15):
        self.p = phys
        self.max_v = max_v
        self.gain = gain
        # Flip if the arm pushes the pendulum the wrong way on your unit.
        self.sign = sign
        # Reference energy: margin * (hanging-to-upright energy) above 0.
        self.e_ref = energy_margin * 2.0 * phys.mp * phys.g * phys.lp

    def energy(self, phi: float, phi_dot: float) -> float:
        p = self.p
        return 0.5 * p.J2 * phi_dot ** 2 + p.mp * p.g * p.lp * (math.cos(phi) - 1.0)

    def voltage(self, state: np.ndarray) -> float:
        _, phi, _, phi_dot = state
        e_err = self.energy(phi, phi_dot) - self.e_ref   # <0 below reference
        u = self.gain * e_err * self._sgn(phi_dot * math.cos(phi))
        return float(np.clip(self.sign * u, -self.max_v, self.max_v))

    @staticmethod
    def _sgn(x: float) -> float:
        return 1.0 if x >= 0.0 else -1.0


class DQNBalanceController:
    """Wraps the trained agent: builds the normalized observation the network
    was trained on (same scaling as ``QubeBalanceEnv``) and returns volts."""

    def __init__(self, agent: DQNAgent, cfg: EnvConfig):
        self.agent = agent
        self.cfg = cfg
        self.abs_v = max(abs(v) for v in cfg.actions_v)
        self.v_prev = 0.0

    def reset(self) -> None:
        self.v_prev = 0.0

    def voltage(self, state: np.ndarray) -> float:
        c = self.cfg
        theta, phi, theta_dot, phi_dot = state
        obs = np.array([theta / c.theta_limit,
                        phi / c.phi_limit,
                        theta_dot / c.theta_dot_scale,
                        phi_dot / c.phi_dot_scale,
                        self.v_prev / self.abs_v], dtype=np.float32)
        v = float(c.actions_v[self.agent.act_greedy(obs)])
        self.v_prev = v
        return v


def in_catch_region(state: np.ndarray) -> bool:
    return abs(state[1]) < CATCH_PHI and abs(state[3]) < CATCH_PHI_DOT


def mode_test(qube: QubeServo3, log_writer) -> None:
    """Low-risk check: passive encoder read, then a short voltage pulse."""
    print("Move the pendulum by hand; angles are printed for 5 s ...")
    timer = RateTimer(50.0)
    for i in range(250):
        s = qube.read_state()
        if i % 10 == 0:
            print(f"  theta {math.degrees(s[0]):7.1f} deg | "
                  f"phi {math.degrees(s[1]):7.1f} deg (0 = upright)")
        log_writer.writerow([i * 0.02, *s, 0.0, "test"])
        timer.sleep()

    input("Encoder check done. Press Enter to apply a 0.3 s +-1 V pulse ...")
    timer = RateTimer(200.0)
    t0 = qube.read_state()[0]
    for k, v in ((1, 1.0), (2, -1.0)):
        for _ in range(60):
            qube.write_voltage(v)
            timer.sleep()
        qube.write_voltage(0.0)
        d = qube.read_state()[0] - t0
        print(f"  {v:+.0f} V pulse -> arm moved {math.degrees(d):+.1f} deg")
        time.sleep(0.5)
    print("If +1 V produced *negative* arm motion, set motor_sign=-1.")


def mode_balance(qube: QubeServo3, agent: DQNAgent, env_cfg: EnvConfig,
                 duration: float, swingup: SwingUpController | None,
                 log_writer) -> None:
    """Main control loop: (optional) swing-up -> DQN balance, with fallback."""
    dqn = DQNBalanceController(agent, env_cfg)
    timer = RateTimer(env_cfg.control_hz)
    t_start = time.perf_counter()
    balancing = False
    n_balance_steps = 0

    if swingup is None:
        print("Manual mode: raise the pendulum near upright by hand; "
              "the DQN engages automatically inside the catch region.")

    while time.perf_counter() - t_start < duration:
        state = qube.read_state()

        if balancing and abs(state[1]) > env_cfg.phi_limit:
            balancing = False           # pendulum fell out of the DQN region
            print(f"  fell after {n_balance_steps * env_cfg.dt:.1f} s of "
                  "balancing; back to swing-up/waiting.")

        if not balancing and in_catch_region(state):
            balancing = True
            n_balance_steps = 0
            dqn.reset()
            print("  catch! DQN balance engaged.")

        if balancing:
            v = dqn.voltage(state)
            n_balance_steps += 1
        elif swingup is not None:
            v = swingup.voltage(state)
        else:
            v = 0.0

        v_applied = qube.write_voltage(v)
        log_writer.writerow([time.perf_counter() - t_start, *state,
                             v_applied, "dqn" if balancing else "swingup"])
        timer.sleep()

    print(f"Session finished ({duration:.0f} s). Last stretch balanced: "
          f"{n_balance_steps * env_cfg.dt:.1f} s.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("test", "balance", "manual"),
                        required=True)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="trained model (.pt); required for balance/manual")
    parser.add_argument("--duration", type=float, default=30.0,
                        help="max run time [s]")
    parser.add_argument("--max-voltage", type=float, default=8.0,
                        help="hard motor-voltage clamp [V]")
    parser.add_argument("--swingup-voltage", type=float, default=2.5,
                        help="voltage cap for the energy swing-up [V]")
    parser.add_argument("--motor-sign", type=float, default=1.0,
                        choices=(1.0, -1.0),
                        help="flip if the test pulse moved the arm backwards")
    args = parser.parse_args()

    env_cfg = EnvConfig()
    phys = PhysicalParams()

    agent = None
    if args.mode in ("balance", "manual"):
        if not args.checkpoint:
            parser.error("--checkpoint is required for balance/manual modes")
        agent = DQNAgent.load(args.checkpoint, DQNConfig(), device="cpu")

    log_dir = Path("hw_logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}.csv"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "theta", "phi", "theta_dot", "phi_dot",
                         "voltage", "controller"])
        try:
            with QubeServo3(max_voltage=args.max_voltage,
                            theta_limit=env_cfg.theta_limit,
                            control_hz=env_cfg.control_hz,
                            motor_sign=args.motor_sign) as qube:
                if args.mode == "test":
                    mode_test(qube, writer)
                else:
                    swingup = None
                    if args.mode == "balance":
                        swingup = SwingUpController(
                            phys, max_v=args.swingup_voltage)
                    mode_balance(qube, agent, env_cfg, args.duration,
                                 swingup, writer)
        except SafetyLimitError as e:
            print(f"SAFETY STOP: {e}")
        except KeyboardInterrupt:
            print("Interrupted by user; motor zeroed, amplifier disabled.")

    print(f"Log written to {log_path}")


if __name__ == "__main__":
    main()
