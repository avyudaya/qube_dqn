#!/usr/bin/env python3
"""Evaluate a trained checkpoint in simulation and plot trajectories.

Usage
-----
    python evaluate.py runs/<run>/best_model.pt
    python evaluate.py runs/<run>/best_model.pt --episodes 20 --robust

``--robust`` additionally evaluates with domain randomization and actuation
delay enabled, which is a rough proxy for hardware transfer.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np

from qube_dqn.config import PhysicalParams, EnvConfig, DQNConfig
from qube_dqn.env import QubeBalanceEnv
from qube_dqn.agent import DQNAgent


def rollout(env: QubeBalanceEnv, agent: DQNAgent, seed: int):
    """One greedy episode; returns (return, steps, trajectory dict)."""
    obs, _ = env.reset(seed=seed)
    traj = {"t": [], "theta": [], "phi": [], "voltage": []}
    total, steps, done, trunc = 0.0, 0, False, False
    while not (done or trunc):
        obs, r, done, trunc, info = env.step(agent.act_greedy(obs))
        total += r
        traj["t"].append(steps * env.cfg.dt)
        traj["theta"].append(info["theta"])
        traj["phi"].append(info["phi"])
        traj["voltage"].append(info["voltage"])
        steps += 1
    return total, steps, {k: np.array(v) for k, v in traj.items()}


def run_suite(agent: DQNAgent, cfg: EnvConfig, episodes: int,
              label: str) -> dict:
    env = QubeBalanceEnv(PhysicalParams(), cfg, seed=0)
    rets, lens, traj0 = [], [], None
    for ep in range(episodes):
        ret, n, traj = rollout(env, agent, seed=100 + ep)
        rets.append(ret)
        lens.append(n)
        if traj0 is None:
            traj0 = traj
    full = sum(1 for n in lens if n >= cfg.max_steps)
    print(f"[{label}] return {np.mean(rets):8.1f} +- {np.std(rets):5.1f} | "
          f"length {np.mean(lens):6.0f}/{cfg.max_steps} | "
          f"survived full episode: {full}/{episodes}")
    return {"traj": traj0, "returns": rets, "lengths": lens}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--robust", action="store_true",
                        help="also evaluate with randomization + delay")
    args = parser.parse_args()

    agent = DQNAgent.load(args.checkpoint, DQNConfig())
    base = dataclasses.replace(EnvConfig(), randomize=False,
                               max_action_delay=0)
    res = run_suite(agent, base, args.episodes, "nominal")

    if args.robust:
        hard = dataclasses.replace(EnvConfig(), randomize=True,
                                   param_jitter=0.15, max_action_delay=2)
        run_suite(agent, hard, args.episodes, "randomized+delay")

    # Plot the first nominal trajectory.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traj = res["traj"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(traj["t"], np.degrees(traj["phi"]))
    axes[0].axhline(np.degrees(base.phi_limit), c="r", ls="--", lw=0.8)
    axes[0].axhline(-np.degrees(base.phi_limit), c="r", ls="--", lw=0.8)
    axes[0].set_ylabel("pendulum $\\phi$ [deg]")
    axes[0].set_title("Greedy policy rollout (simulation)")
    axes[1].plot(traj["t"], np.degrees(traj["theta"]))
    axes[1].set_ylabel("arm $\\theta$ [deg]")
    axes[2].step(traj["t"], traj["voltage"], where="post")
    axes[2].set_ylabel("motor voltage [V]")
    axes[2].set_xlabel("time [s]")
    fig.tight_layout()
    out = Path(args.checkpoint).parent / "eval_trajectory.png"
    fig.savefig(out, dpi=150)
    print(f"Trajectory plot saved to {out}")


if __name__ == "__main__":
    main()
