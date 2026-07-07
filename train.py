#!/usr/bin/env python3
"""Train the Double-DQN balance controller in simulation.

Usage
-----
    python train.py                        # full run with default config
    python train.py --steps 50000         # shorter run
    python train.py --out runs/exp1       # custom output directory

Outputs (written to the run directory):

    config.json      -- full configuration for reproducibility
    log.csv          -- per-episode training log (reward, length, loss, eps)
    eval.csv         -- periodic greedy-policy evaluation results
    best_model.pt    -- checkpoint with the best evaluation return
    final_model.pt   -- checkpoint at the end of training
    training_curves.png -- reward / episode length / loss / epsilon plots
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from qube_dqn.config import PhysicalParams, EnvConfig, DQNConfig, config_dict
from qube_dqn.env import QubeBalanceEnv
from qube_dqn.agent import DQNAgent
from qube_dqn.replay import ReplayBuffer


def evaluate(agent: DQNAgent, phys: PhysicalParams, env_cfg: EnvConfig,
             episodes: int, seed: int) -> tuple[float, float]:
    """Run the greedy policy on a *non-randomized* env; return mean return
    and mean episode length (steps survived)."""
    import dataclasses
    cfg = dataclasses.replace(env_cfg, randomize=False, max_action_delay=0)
    env = QubeBalanceEnv(phys, cfg, seed=seed)
    returns, lengths = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = trunc = False
        total, steps = 0.0, 0
        while not (done or trunc):
            obs, r, done, trunc, _ = env.step(agent.act_greedy(obs))
            total += r
            steps += 1
        returns.append(total)
        lengths.append(steps)
    return float(np.mean(returns)), float(np.mean(lengths))


def plot_curves(run_dir: Path) -> None:
    """Render training curves from the CSV logs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = np.genfromtxt(run_dir / "log.csv", delimiter=",", names=True)
    ev = np.genfromtxt(run_dir / "eval.csv", delimiter=",", names=True)

    def smooth(y, k=25):
        if len(y) < k:
            return y
        return np.convolve(y, np.ones(k) / k, mode="valid")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(log["step"], log["reward"], alpha=0.25, label="episode")
    ax.plot(log["step"][len(log["step"]) - len(smooth(log["reward"])):],
            smooth(log["reward"]), label="smoothed")
    ax.plot(ev["step"], ev["mean_return"], "o-", label="eval (greedy)")
    ax.set_title("Episode return"); ax.set_xlabel("env steps"); ax.legend()

    ax = axes[0, 1]
    ax.plot(log["step"], log["length"], alpha=0.25)
    ax.plot(log["step"][len(log["step"]) - len(smooth(log["length"])):],
            smooth(log["length"]))
    ax.plot(ev["step"], ev["mean_length"], "o-")
    ax.axhline(EnvConfig().max_steps, color="k", ls="--", lw=0.8,
               label="max (survived full episode)")
    ax.set_title("Episode length (stability)"); ax.set_xlabel("env steps")
    ax.legend()

    ax = axes[1, 0]
    mask = log["loss"] > 0
    ax.semilogy(log["step"][mask], log["loss"][mask], alpha=0.6)
    ax.set_title("TD loss (Huber)"); ax.set_xlabel("env steps")

    ax = axes[1, 1]
    ax.plot(log["step"], log["epsilon"])
    ax.set_title("Exploration epsilon"); ax.set_xlabel("env steps")

    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=None,
                        help="override total env steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=None,
                        help="output directory (default: runs/<timestamp>)")
    args = parser.parse_args()

    phys = PhysicalParams()
    env_cfg = EnvConfig()
    dqn_cfg = DQNConfig(seed=args.seed)
    if args.steps is not None:
        dqn_cfg.total_steps = args.steps

    run_dir = Path(args.out or f"runs/{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(config_dict(phys, env_cfg, dqn_cfg), indent=2))

    env = QubeBalanceEnv(phys, env_cfg, seed=args.seed)
    agent = DQNAgent(env.observation_space.shape[0],
                     env.action_space.n, dqn_cfg)
    buffer = ReplayBuffer(dqn_cfg.buffer_size,
                          env.observation_space.shape[0], seed=args.seed)

    log_f = open(run_dir / "log.csv", "w", newline="")
    log_w = csv.writer(log_f)
    log_w.writerow(["step", "episode", "reward", "length", "loss", "epsilon"])
    eval_f = open(run_dir / "eval.csv", "w", newline="")
    eval_w = csv.writer(eval_f)
    eval_w.writerow(["step", "mean_return", "mean_length"])

    obs, _ = env.reset(seed=args.seed)
    ep_reward, ep_len, ep_losses, episode = 0.0, 0, [], 0
    best_eval = -np.inf
    next_eval = dqn_cfg.eval_every
    t0 = time.time()

    for step in range(1, dqn_cfg.total_steps + 1):
        agent.env_steps = step
        action = agent.select_action(obs)
        next_obs, reward, done, trunc, _ = env.step(action)
        # Store `done` only for true terminations (fall), not truncations,
        # so bootstrapping stays correct at the time limit.
        buffer.add(obs, action, reward, next_obs, done)
        obs = next_obs
        ep_reward += reward
        ep_len += 1

        if step >= dqn_cfg.learning_starts and step % dqn_cfg.train_freq == 0:
            ep_losses.append(agent.update(buffer))

        if done or trunc:
            episode += 1
            mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
            log_w.writerow([step, episode, f"{ep_reward:.2f}", ep_len,
                            f"{mean_loss:.5f}", f"{agent.epsilon():.3f}"])
            if episode % 25 == 0:
                log_f.flush()
                print(f"step {step:>7d} | ep {episode:>5d} | "
                      f"R {ep_reward:8.1f} | len {ep_len:>4d} | "
                      f"eps {agent.epsilon():.2f} | "
                      f"{step / (time.time() - t0):.0f} steps/s")
            obs, _ = env.reset()
            ep_reward, ep_len, ep_losses = 0.0, 0, []

        if step >= next_eval:
            next_eval += dqn_cfg.eval_every
            mean_ret, mean_len = evaluate(agent, phys, env_cfg,
                                          dqn_cfg.eval_episodes, seed=1234)
            eval_w.writerow([step, f"{mean_ret:.2f}", f"{mean_len:.1f}"])
            eval_f.flush()
            print(f"  [eval @ {step}] return {mean_ret:.1f} | "
                  f"length {mean_len:.0f}/{env_cfg.max_steps}")
            if mean_ret > best_eval:
                best_eval = mean_ret
                agent.save(run_dir / "best_model.pt")

    agent.save(run_dir / "final_model.pt")
    log_f.close()
    eval_f.close()
    plot_curves(run_dir)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. "
          f"Best eval return {best_eval:.1f}. Artifacts in {run_dir}/")


if __name__ == "__main__":
    main()
