# DQN Balance Controller for the Quanser QUBE-Servo 3

A Deep-Q-Network (Double-DQN with a dueling head) that stabilizes the rotary
inverted pendulum of the Quanser QUBE-Servo 3 in the upright position.  The
agent is trained entirely in a nonlinear Furuta-pendulum simulation with
domain randomization and deployed zero-shot on the real hardware, where an
energy-based swing-up brings the pendulum into the catch region before the
DQN takes over.

## Project structure

```
qube_dqn/
    config.py      All physical parameters and hyperparameters (single source of truth)
    dynamics.py    Nonlinear Furuta-pendulum model, RK4 integrator
    env.py         Gymnasium training environment (reward, termination, sim2real noise)
    networks.py    MLP and dueling Q-network architectures
    replay.py      Uniform experience-replay buffer
    agent.py       Double-DQN agent (exploration, learning step, checkpointing)
    hardware.py    Safety-oriented wrapper around the Quanser HIL driver
train.py           Train in simulation, log curves, save checkpoints
evaluate.py        Evaluate a checkpoint in simulation, plot trajectories
run_hardware.py    Deploy on the real QUBE-Servo 3 (test / balance / manual modes)
report/report.md   Written report
requirements.txt   Python dependencies
```

## Installation

Python 3.10+ is required.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For **hardware deployment** the lab PC additionally needs the Quanser
Python API (`quanser.hardware`), which ships with QUARC / the Quanser
Software Development Kit. It is *not* needed for training or simulation.

## Reproducing the results

### 1. Train in simulation (~5 min on a laptop CPU)

```bash
python train.py --seed 0 --out runs/final
```

This writes to `runs/final/`: the full config (`config.json`), per-episode
logs (`log.csv`), periodic greedy evaluations (`eval.csv`), the training
curves (`training_curves.png`) and two checkpoints (`best_model.pt`,
`final_model.pt`).

### 2. Evaluate in simulation

```bash
python evaluate.py runs/final/best_model.pt --episodes 20 --robust
```

Reports mean return and survival length on the nominal model and (with
`--robust`) under ±15 % parameter mismatch plus 2 control steps of actuation
latency, and saves a trajectory plot next to the checkpoint.

### 3. Deploy on the QUBE-Servo 3

Always run the low-risk hardware check first (lab safety rules):

```bash
python run_hardware.py --mode test
```

This passively prints encoder angles while you move the pendulum by hand,
then applies a short ±1 V pulse. **If the +1 V pulse moves the arm in the
negative direction, add `--motor-sign -1` to all subsequent commands.**

First balance test — raise the pendulum by hand, the DQN engages
automatically inside the catch region (|phi| < 12°):

```bash
python run_hardware.py --mode manual --checkpoint runs/final/best_model.pt
```

Full demo with automatic energy-based swing-up:

```bash
python run_hardware.py --mode balance --checkpoint runs/final/best_model.pt --duration 60
```

Every hardware run logs all states and voltages to `hw_logs/*.csv`.

## How it works

* **State** (5-D, normalized): arm angle θ, pendulum angle φ (0 = upright),
  both angular velocities, and the previously applied voltage.
* **Actions**: 7 discrete motor voltages {−5, −2, −0.6, 0, +0.6, +2, +5} V.
* **Reward**: +1 per step alive, minus quadratic penalties on angles,
  velocities, voltage magnitude and voltage *changes* (anti-chattering),
  −5 on falling.
* **Algorithm**: Double-DQN targets, dueling head, soft target updates,
  Huber loss, ε-greedy exploration with linear decay. See
  `report/report.md` for the full hyperparameter table.
* **Sim-to-real**: ±10 % physical-parameter randomization per episode,
  encoder quantization (2048 counts/rev), velocity noise, and random
  actuation latency during training.

## Safety notes

* Motor voltage is hard-clamped in `hardware.py` on every single write
  (default 8 V; swing-up capped at 2.5 V).
* An arm software limit (±115°) cuts the motor immediately if exceeded.
* Ctrl+C or any exception zeroes the motor and disables the amplifier
  (guaranteed by a context manager).
* Every session has a bounded duration (`--duration`).
