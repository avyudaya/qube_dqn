"""Safety-oriented wrapper around the Quanser HIL driver for the QUBE-Servo 3.

This module isolates every direct hardware access behind :class:`QubeServo3`
so the rest of the code never touches the Quanser API.  Built-in safety
measures (cannot be bypassed by callers):

* motor voltage is hard-clamped to ``max_voltage`` on every write,
* an arm-angle software limit: exceeding it immediately zeroes the motor
  and raises :class:`SafetyLimitError`,
* the context manager guarantees the motor is zeroed and the amplifier
  disabled on *any* exit path, including exceptions and Ctrl+C.

Angle conventions
-----------------
At power-up the pendulum hangs straight down and both encoders read zero.
The driver therefore measures the pendulum angle ``alpha`` from the *down*
position; :meth:`read_state` converts it to the simulation convention
``phi`` measured from the *upright* position (phi = 0 <=> inverted) via
``phi = wrap(alpha - pi)``.

Velocities are estimated with a first-order low-pass filtered finite
difference (the QUBE-Servo 3 has no tachometer on these channels).
"""

from __future__ import annotations

import math
import time
from typing import Tuple

import numpy as np

# Channel map for the QUBE-Servo 3 USB (see Quanser HIL documentation).
BOARD_TYPE = "qube_servo3_usb"
BOARD_ID = "0"
ENC_ARM = 0            # rotary-arm encoder channel
ENC_PEND = 1           # pendulum encoder channel
AO_MOTOR = 0           # analog output channel driving the motor amplifier
DO_AMP_ENABLE = 0      # digital output channel enabling the amplifier
COUNTS_PER_REV = 2048  # quadrature counts per revolution (both encoders)


class SafetyLimitError(RuntimeError):
    """Raised when a software safety limit is violated; motor already zeroed."""


def wrap(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class VelocityFilter:
    """Low-pass filtered finite-difference velocity estimator.

    ``fc`` is the filter cut-off frequency in Hz; 50 Hz keeps the estimate
    responsive at a 200 Hz loop rate while suppressing encoder quantization
    noise.

    The raw difference is divided by the *measured* elapsed time (the control
    loop period jitters on a non-realtime OS), and the filter coefficient is
    recomputed per sample accordingly.  Samples closer together than a
    quarter of the nominal period are accumulated rather than differentiated:
    over such short baselines a single encoder count corresponds to a huge
    velocity, so differentiating them injects large spikes.
    """

    def __init__(self, fc: float, dt: float):
        self.fc = fc
        self.min_dt = 0.25 * dt
        self._prev_pos: float | None = None
        self._prev_t: float | None = None
        self._vel = 0.0

    def update(self, pos: float, t: float) -> float:
        if self._prev_pos is None:
            self._prev_pos, self._prev_t = pos, t
            return 0.0
        dt = t - self._prev_t
        if dt < self.min_dt:
            return self._vel
        raw = (pos - self._prev_pos) / dt
        self._prev_pos, self._prev_t = pos, t
        alpha = (2.0 * math.pi * self.fc * dt) / (1.0 + 2.0 * math.pi * self.fc * dt)
        self._vel += alpha * (raw - self._vel)
        return self._vel


class QubeServo3:
    """Context-managed interface to the physical QUBE-Servo 3.

    Parameters
    ----------
    max_voltage:
        Hard clamp applied to every motor command [V].  Keep well below the
        amplifier limit for safe operation.
    theta_limit:
        Arm-angle software limit [rad]; violation stops the motor and raises.
    control_hz:
        Loop rate used to configure the velocity filters.
    """

    def __init__(self, max_voltage: float = 8.0,
                 theta_limit: float = 2.0,
                 control_hz: float = 200.0,
                 motor_sign: float = 1.0):
        self.max_voltage = float(max_voltage)
        self.theta_limit = float(theta_limit)
        self.dt = 1.0 / control_hz
        # Flip if positive voltage does not produce positive arm rotation
        # under the convention used in simulation.
        self.motor_sign = float(motor_sign)
        self._card = None
        self._theta0 = 0.0
        self._alpha0 = 0.0
        self._f_theta = VelocityFilter(fc=50.0, dt=self.dt)
        self._f_phi = VelocityFilter(fc=50.0, dt=self.dt)
        # Last theta seen by read_state(), used by write_voltage() for the
        # safety check so a write does not need a second USB round-trip.
        self._last_theta = 0.0
        self._last_theta_t = -math.inf

    # ------------------------------------------------------------- lifecycle
    def __enter__(self) -> "QubeServo3":
        from quanser.hardware import HIL   # imported lazily: only on hardware
        self._card = HIL()
        self._card.open(BOARD_TYPE, BOARD_ID)
        # Enable the amplifier, make sure the motor command is zero first.
        self._write_voltage_raw(0.0)
        self._card.write_digital(np.array([DO_AMP_ENABLE], dtype=np.uint32), 1,
                                 np.array([1], dtype=np.int8))
        # Zero both angles at the current (pendulum-down, arm wherever) pose.
        t, a = self._read_encoders_rad()
        self._theta0, self._alpha0 = t, a
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Zero the motor, disable the amplifier and release the board."""
        if self._card is None:
            return
        try:
            self._write_voltage_raw(0.0)
            self._card.write_digital(np.array([DO_AMP_ENABLE], dtype=np.uint32),
                                     1, np.array([0], dtype=np.int8))
        finally:
            self._card.close()
            self._card = None

    # ------------------------------------------------------------------- I/O
    def _read_encoders_rad(self) -> Tuple[float, float]:
        buf = np.zeros(2, dtype=np.int32)
        self._card.read_encoder(np.array([ENC_ARM, ENC_PEND],
                                         dtype=np.uint32), 2, buf)
        scale = 2.0 * math.pi / COUNTS_PER_REV
        return float(buf[0]) * scale, float(buf[1]) * scale

    def _write_voltage_raw(self, v: float) -> None:
        self._card.write_analog(np.array([AO_MOTOR], dtype=np.uint32), 1,
                                np.array([v], dtype=np.float64))

    def read_state(self) -> np.ndarray:
        """Return ``[theta, phi, theta_dot, phi_dot]`` in simulation convention.

        theta: arm angle relative to the calibration pose, phi: pendulum
        angle from upright, wrapped to (-pi, pi].
        """
        now = time.perf_counter()
        t_raw, a_raw = self._read_encoders_rad()
        theta = t_raw - self._theta0
        alpha = a_raw - self._alpha0          # 0 = hanging down
        phi = wrap(alpha - math.pi)           # 0 = upright
        theta_dot = self._f_theta.update(theta, now)
        # Differentiate the unwrapped pendulum angle to avoid +-pi jumps.
        phi_dot = self._f_phi.update(alpha, now)
        self._last_theta, self._last_theta_t = theta, now
        return np.array([theta, phi, theta_dot, phi_dot])

    def write_voltage(self, v: float) -> float:
        """Clamp and apply a motor voltage; returns the value actually sent.

        Raises :class:`SafetyLimitError` (after zeroing the motor) if the
        arm is beyond the software limit.  The check reuses the arm angle
        from a recent :meth:`read_state` when available (avoiding a second
        USB transaction per control step); otherwise it reads the encoder.
        """
        if time.perf_counter() - self._last_theta_t < 2.0 * self.dt:
            theta = self._last_theta
        else:
            theta = self._read_encoders_rad()[0] - self._theta0
        if abs(theta) > self.theta_limit:
            self._write_voltage_raw(0.0)
            raise SafetyLimitError(
                f"Arm angle {math.degrees(theta):.0f} deg exceeded the "
                f"{math.degrees(self.theta_limit):.0f} deg software limit; "
                "motor stopped.")
        v = float(np.clip(v, -self.max_voltage, self.max_voltage))
        self._write_voltage_raw(self.motor_sign * v)
        return v


class RateTimer:
    """Simple busy-sleep loop-rate keeper for the real-time control loop."""

    def __init__(self, hz: float):
        self.dt = 1.0 / hz
        self._next = time.perf_counter() + self.dt

    def sleep(self) -> float:
        """Sleep until the next tick; returns lateness [s] (>0 == overrun).

        If the loop overran by more than one period the missed ticks are
        dropped (the schedule is re-anchored to *now*) instead of firing
        several back-to-back iterations to catch up: near-zero intervals
        would corrupt the velocity filters downstream.
        """
        now = time.perf_counter()
        late = now - self._next
        if late < 0:
            time.sleep(-late)
            self._next += self.dt
        else:
            self._next = now + self.dt
        return max(0.0, late)
