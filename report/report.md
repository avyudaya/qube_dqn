# Reinforcement-Learning Control of the Quanser QUBE-Servo 3 Inverted Pendulum

**Method: Double-DQN with a dueling architecture, trained in simulation with
domain randomization, deployed zero-shot on hardware.**

---

## 1. Theory

### 1.1 Problem as a Markov Decision Process

The balance task is formulated as an MDP \((\mathcal{S}, \mathcal{A}, P, r, \gamma)\):

* **State** \(s \in \mathbb{R}^5\): the normalized vector
  \([\theta/\theta_{\max},\; \phi/\phi_{\max},\; \dot\theta/\dot\theta_s,\; \dot\phi/\dot\phi_s,\; V_{prev}/V_a]\),
  where \(\theta\) is the rotary-arm angle, \(\phi\) the pendulum angle
  measured from **upright** (\(\phi=0\) inverted), and \(V_{prev}\) the
  previously applied voltage. Including \(V_{prev}\) makes the
  action-smoothness penalty (Sec. 3.3) Markovian.
* **Action** \(a \in \{0,\dots,6\}\): an index into a fixed set of motor
  voltages \(\{-5, -2, -0.6, 0, 0.6, 2, 5\}\) V. DQN requires a discrete
  action space; the mixed coarse/fine grid gives both authority for large
  corrections and finesse near equilibrium.
* **Transition** \(P\): the (unknown to the agent) Furuta-pendulum dynamics.
* **Reward** \(r\): Sec. 3.3.
* **Discount** \(\gamma = 0.995\), i.e. an effective horizon of
  \(1/(1-\gamma) = 200\) steps \(=\) 1 s at the 200 Hz control rate.

### 1.2 Q-learning and DQN

The action-value function of a policy \(\pi\) is
\(Q^\pi(s,a) = \mathbb{E}[\sum_t \gamma^t r_t \mid s_0=s, a_0=a]\).
The optimal \(Q^*\) satisfies the Bellman optimality equation

\[
Q^*(s,a) = \mathbb{E}\big[r + \gamma \max_{a'} Q^*(s',a')\big].
\]

DQN (Mnih et al., 2015) approximates \(Q^*\) with a neural network
\(Q_\theta\) and makes Q-learning stable with function approximation via:

1. **Experience replay** — transitions are stored in a buffer and sampled
   i.i.d., breaking the temporal correlation of on-policy data.
2. **Target network** — the bootstrap target uses a slowly-updated copy
   \(Q_{\theta^-}\), preventing the "chasing its own tail" instability.

### 1.3 Improvements used

* **Double-DQN** (van Hasselt et al., 2016). The vanilla target
  \(r + \gamma\max_{a'}Q_{\theta^-}(s',a')\) both *selects* and *evaluates*
  \(a'\) with the same network, which overestimates values under noise. We
  decouple them:
  \(y = r + \gamma\, Q_{\theta^-}\!\big(s', \arg\max_{a'} Q_\theta(s',a')\big)\).
* **Dueling architecture** (Wang et al., 2016).
  \(Q(s,a) = V(s) + A(s,a) - \tfrac{1}{|\mathcal{A}|}\sum_{a'}A(s,a')\).
  Near upright many actions are almost equivalent; learning a shared state
  value \(V(s)\) speeds up and stabilizes learning.
* **Soft target updates** \(\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-\)
  with \(\tau = 0.005\), smoother than periodic hard copies.
* **Huber loss + gradient clipping** to limit the effect of outlier TD errors.

Prioritized experience replay was tried but brought no measurable benefit on
this short-horizon, dense-reward task, so uniform replay was kept.

## 2. Plant model (simulation)

Training on hardware would need thousands of episodes with physical resets,
so the agent is trained in a nonlinear simulation of the QUBE-Servo 3.
The Furuta pendulum has generalized coordinates \(q = [\theta, \phi]^T\) and
Lagrangian dynamics \(M(q)\ddot q + C(q,\dot q)\dot q + G(q) = [\tau, 0]^T\)
with

\[
M = \begin{bmatrix}
J_r + m_pL_r^2 + m_pl_p^2\sin^2\phi & m_pL_rl_p\cos\phi\\
m_pL_rl_p\cos\phi & J_2
\end{bmatrix},\qquad
G = \begin{bmatrix}0\\ -m_pgl_p\sin\phi\end{bmatrix},
\]

Coriolis/centrifugal and viscous-damping terms as implemented in
`qube_dqn/dynamics.py`, and the DC-motor torque \(\tau = k_t(V - k_m\dot\theta)/R_m\).
Nominal parameters follow the Quanser QUBE-Servo 3 documentation
(\(R_m = 8.4\,\Omega\), \(k_t = k_m = 0.042\), \(m_p = 24\) g, \(L_p = 129\) mm,
\(L_r = 85\) mm, ...). The ODE is integrated with classic RK4 at 1 kHz
(5 substeps per 5 ms control period).

**Sanity checks:** the upright equilibrium is unstable (a 0.01 rad
perturbation diverges), the hanging equilibrium is stable, and positive
voltage produces positive arm acceleration.

## 3. Methodology

### 3.1 Task decomposition: swing-up vs. balance

The demo requirement is *stable upright balancing*. Learning swing-up **and**
balance in one discrete-action policy is possible but needs much longer
training and produces aggressive swings that are undesirable on hardware.
The task is therefore decomposed:

* **Swing-up**: a classical energy controller (Åström & Furuta, 2000)
  regulates the pendulum energy toward the upright value with a small
  voltage (≤ 2.5 V), i.e. a deliberately gentle, safe swing-up. A "manual"
  mode (raise the pendulum by hand) is also provided.
* **Balance (the RL contribution)**: once \(|\phi| < 12^\circ\) and
  \(|\dot\phi| < 12\) rad/s, the DQN policy takes over. If the pendulum ever
  leaves \(|\phi| < 20^\circ\) the system falls back to swing-up
  automatically.

### 3.2 Training environment

Episodes start near upright: \(\phi \sim U(\pm 0.15)\) rad,
\(\theta \sim U(\pm 0.4)\) rad, velocities \(U(\pm 0.5)\) rad/s — a superset
of the hardware catch region. An episode terminates when
\(|\phi| > 20^\circ\) (fell) or \(|\theta| > 115^\circ\) (arm limit), and is
truncated after 2000 steps (10 s). Time-limit truncations are **not**
stored as terminal in the replay buffer so bootstrapping stays unbiased.

### 3.3 Reward design

\[
r = 1
- 0.50\left(\tfrac{\phi}{\phi_{\max}}\right)^2
- 0.25\left(\tfrac{\theta}{\theta_{\max}}\right)^2
- 0.05\left(\tfrac{\dot\phi}{8}\right)^2
- 0.02\left(\tfrac{\dot\theta}{12}\right)^2
- 0.03\left(\tfrac{V}{5}\right)^2
- 0.05\left(\tfrac{\Delta V}{10}\right)^2,
\]

with an additional \(-5\) on falling. Rationale:

* the **+1 alive bonus** dominates and directly encodes "do not fall";
* the \(\phi\) and \(\theta\) terms center the pendulum upright *and* keep
  the arm near its calibration pose (away from the software limits);
* small velocity and voltage terms damp the behavior;
* the **\(\Delta V\) term penalizes action switching**, which was decisive
  for the "visibly steady, no growing oscillations" requirement — without
  it the discrete policy chatters between ±2 V and excites arm oscillation.

### 3.4 Exploration

ε-greedy with linear decay from 1.0 to 0.05 over 80 k steps, held at 0.05
afterwards. Random actions near upright quickly topple the pendulum, so
early episodes are short; the decay horizon was chosen so that ε is low by
the time episodes reach the 10 s cap.

### 3.5 Sim-to-real transfer

The greedy policy is deployed zero-shot; robustness comes from training-time
randomization (new draw each episode):

| Mechanism | Range |
|---|---|
| Physical parameters (\(m_p, L_p, L_r, R_m, k_t, k_m\), damping, …) | ±10 % |
| Encoder quantization | \(2\pi/2048\) rad (real resolution) |
| Velocity-estimate noise | Gaussian, σ = 0.05 rad/s |
| Actuation latency | 0–1 control steps, constant per episode |

On hardware, velocities are estimated by a 50 Hz low-pass filtered finite
difference of the encoder angles — the same order of noise the agent saw in
training.

### 3.6 Hyperparameters

| Hyperparameter | Value |
|---|---|
| Control rate | 200 Hz (dt = 5 ms) |
| Actions (motor voltage) | {−5, −2, −0.6, 0, 0.6, 2, 5} V |
| Network | MLP 5→256→256, dueling heads |
| Discount γ | 0.995 |
| Optimizer / learning rate | Adam / 3·10⁻⁴ |
| Batch size | 128 |
| Replay buffer | 200 000 |
| Learning starts | 5 000 steps |
| Gradient step every | 2 env steps |
| Target update | soft, τ = 0.005 |
| Loss | Huber (smooth-L1), grad-norm clip 10 |
| ε schedule | 1.0 → 0.05, linear over 80 k steps |
| Total env steps | 300 000 |
| Episode cap | 2 000 steps (10 s) |
| Seed | 0 |

## 4. Results

*(see `runs/final/training_curves.png` and `runs/final/eval_trajectory.png`)*

* **Training curves**: episode length grows as ε decays and the greedy
  evaluation policy first reaches the full 2000-step (10 s) cap around
  70 k steps. Training then exhibits the well-known DQN instability:
  performance periodically collapses and recovers (visible as cycles in
  the return/length curves). This is handled by **best-checkpoint
  selection** — the checkpoint with the highest greedy-evaluation return is
  the one deployed (return 1987 of a maximum ≈ 2000).
* **Nominal evaluation** (`best_model.pt`): mean return 1986.7 ± 1.4; the
  greedy policy survives the full 10 s episode in **20/20** episodes.
* **Robustness evaluation** (±15 % parameter mismatch — *more* than the
  ±10 % seen in training — plus 2 control steps of actuation latency):
  mean return 1979.0 ± 12.4, full-episode survival **20/20**, supporting
  zero-shot hardware transfer.
* **Behavior** (see `eval_trajectory.png`): after the initial catch
  (< 0.5 s) the pendulum stays within about ±2° of upright with no growing
  oscillation; the arm is brought back near its center and held there. The
  policy idles at 0 V most of the time and issues short ±2 V (rarely ±5 V)
  correction pulses — the ΔV penalty keeps switching sparse instead of
  bang-bang chattering.

**Failure cases observed during development:**

* *DQN instability / catastrophic forgetting*: with ε held at 0.05, the
  online policy occasionally unlearns the balance behavior before
  recovering. Mitigations used: soft target updates, Double-DQN targets,
  and deploying the best evaluated checkpoint rather than the final one.

* *No ΔV penalty* → bang-bang chattering between ±2 V: the pendulum stayed
  up but oscillated visibly, and the arm drifted; this violates the "steady
  behavior" requirement and motivated the smoothness term plus \(V_{prev}\)
  in the state.
* *γ = 0.99 or lower* → the effective horizon (< 0.5 s) was too short to
  penalize slow arm drift toward the limit.
* *Only large actions (±5 V)* → coarse quantization near equilibrium caused
  limit cycles; adding the ±0.6 V fine actions removed them.
* *No domain randomization* → the policy balanced in simulation but was
  brittle under parameter perturbation in the robustness evaluation.

## 5. Safety considerations

Implemented in `qube_dqn/hardware.py` / `run_hardware.py` and followed in
the lab:

1. **Voltage clamp** on every single write (8 V hard limit — the QUBE-Servo 3
   nominal motor voltage; swing-up additionally capped at 2.5 V, the DQN's
   largest action is 5 V).
2. **Arm software limit ±115°**: the motor is zeroed immediately and the run
   aborts before the arm can reach a mechanical stop at speed.
3. **Guaranteed shutdown**: a context manager zeroes the motor and disables
   the amplifier on any exit path (exception, Ctrl+C, safety stop).
4. **Bounded session time** (`--duration`, default 30 s).
5. **Staged bring-up** per the lab rules: `--mode test` (passive encoder
   check + ±1 V pulse to verify the motor sign) → `--mode manual`
   (hand-raised catch, no swing-up) → `--mode balance` (full demo).
6. If the hardware behaves unexpectedly: Ctrl+C (safe by design), power off,
   inform Dr.-Ing. Qais Yousef.

## 6. Reproducibility

* All parameters live in `qube_dqn/config.py`; every run dumps its complete
  configuration to `runs/<run>/config.json`.
* Seeds control NumPy and PyTorch (`--seed`, default 0); training logs
  (`log.csv`, `eval.csv`) and hardware logs (`hw_logs/*.csv`) are written
  automatically.
* Exact commands: see README ("Reproducing the results"). Training takes
  ~5 min on a laptop CPU; no GPU required.

## References

* Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015.
* van Hasselt, Guez, Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI, 2016.
* Wang et al., *Dueling Network Architectures for Deep RL*, ICML, 2016.
* Åström & Furuta, *Swinging up a pendulum by energy control*, Automatica, 2000.
* Cazzolato & Prime, *On the Dynamics of the Furuta Pendulum*, J. Control Sci. Eng., 2011.
* Quanser, *QUBE-Servo 3 User Manual*.
