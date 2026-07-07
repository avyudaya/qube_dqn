"""Nonlinear Furuta-pendulum model of the Quanser QUBE-Servo 3.

The model is the standard two-degree-of-freedom rotary inverted pendulum
derived via Lagrangian mechanics (see e.g. Cazzolato & Prime, "On the
Dynamics of the Furuta Pendulum", 2011, and the Quanser QUBE-Servo
courseware).  State vector:

    x = [theta, phi, theta_dot, phi_dot]

where ``theta`` is the rotary-arm angle and ``phi`` is the pendulum angle
measured from the **upright** position (phi = 0 <=> inverted, phi = +-pi <=>
hanging down).  The input is the DC-motor voltage ``V``.

Equations of motion (M(q) q_ddot + C(q, q_dot) + G(q) = [tau, 0]^T):

    M11 = Jr + mp*Lr^2 + mp*lp^2*sin^2(phi)
    M12 = mp*Lr*lp*cos(phi)
    M22 = J2                       (pendulum inertia about its pivot)

    C1  = 2*mp*lp^2*sin(phi)*cos(phi)*theta_dot*phi_dot
          - mp*Lr*lp*sin(phi)*phi_dot^2 + br*theta_dot
    C2  = -mp*lp^2*sin(phi)*cos(phi)*theta_dot^2 + bp*phi_dot
    G2  = -mp*g*lp*sin(phi)        (destabilizing: upright is unstable)

    tau = kt*(V - km*theta_dot)/Rm  (DC motor with back-EMF)

Integration uses classic fourth-order Runge-Kutta.
"""

from __future__ import annotations

import numpy as np

from .config import PhysicalParams


class FurutaDynamics:
    """RK4-integrated nonlinear dynamics of the QUBE-Servo 3.

    Parameters
    ----------
    params:
        Physical parameters.  A perturbed copy can be passed to implement
        domain randomization; this class never mutates it.
    """

    def __init__(self, params: PhysicalParams):
        self.p = params
        # Pre-compute constant lumped terms.
        self._mp_lp2 = params.mp * params.lp ** 2
        self._mp_Lr_lp = params.mp * params.Lr * params.lp
        self._mp_g_lp = params.mp * params.g * params.lp
        self._Jr_arm = params.Jr + params.mp * params.Lr ** 2
        self._J2 = params.J2

    # ------------------------------------------------------------------ model
    def motor_torque(self, voltage: float, theta_dot: float) -> float:
        """Torque produced by the DC motor including back-EMF."""
        p = self.p
        return p.kt * (voltage - p.km * theta_dot) / p.Rm

    def _xdot(self, x: np.ndarray, voltage: float) -> np.ndarray:
        """Continuous-time state derivative f(x, u)."""
        theta, phi, theta_dot, phi_dot = x
        p = self.p
        s, c = np.sin(phi), np.cos(phi)

        tau = self.motor_torque(voltage, theta_dot)

        # Mass matrix (symmetric, positive definite).
        m11 = self._Jr_arm + self._mp_lp2 * s * s
        m12 = self._mp_Lr_lp * c
        m22 = self._J2

        # Coriolis/centrifugal + damping, gravity.
        c1 = (2.0 * self._mp_lp2 * s * c * theta_dot * phi_dot
              - self._mp_Lr_lp * s * phi_dot ** 2
              + p.br * theta_dot)
        c2 = (-self._mp_lp2 * s * c * theta_dot ** 2
              + p.bp * phi_dot
              - self._mp_g_lp * s)

        # Solve M * q_ddot = rhs  (2x2 analytic inverse).
        rhs1 = tau - c1
        rhs2 = -c2
        det = m11 * m22 - m12 * m12
        theta_ddot = (m22 * rhs1 - m12 * rhs2) / det
        phi_ddot = (m11 * rhs2 - m12 * rhs1) / det

        return np.array([theta_dot, phi_dot, theta_ddot, phi_ddot])

    # -------------------------------------------------------------- integrate
    def step(self, x: np.ndarray, voltage: float, dt: float,
             substeps: int = 1) -> np.ndarray:
        """Advance the state by ``dt`` seconds under a zero-order-hold voltage.

        The step is split into ``substeps`` RK4 sub-integrations for accuracy
        (the pendulum dynamics are fast relative to a 5 ms control period).
        """
        h = dt / substeps
        for _ in range(substeps):
            k1 = self._xdot(x, voltage)
            k2 = self._xdot(x + 0.5 * h * k1, voltage)
            k3 = self._xdot(x + 0.5 * h * k2, voltage)
            k4 = self._xdot(x + h * k3, voltage)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return x


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)
