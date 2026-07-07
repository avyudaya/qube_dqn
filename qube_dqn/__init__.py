"""DQN balance controller for the Quanser QUBE-Servo 3 rotary inverted pendulum.

Package layout
--------------
config    -- dataclasses holding physical parameters and all hyperparameters
dynamics  -- nonlinear Furuta-pendulum model of the QUBE-Servo 3 (RK4 integrator)
env       -- Gymnasium environment used for training (reward, termination, noise)
networks  -- Q-network architectures (MLP, optional dueling head)
replay    -- uniform experience-replay buffer
agent     -- Double-DQN agent (action selection, learning step, checkpointing)
hardware  -- thin, safety-oriented wrapper around the Quanser HIL driver
"""

__version__ = "1.0.0"
