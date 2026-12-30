"""3D constant-velocity Kalman filter with rolling damping for dynamic object tracking.

Estimates target position `p = [x, y, z]` and velocity `v = [vx, vy, vz]` in robot
base coordinates (metres, m/s) at 30-60 Hz and predicts latency-compensated future
intercept points `p(t + tau)` for closed-loop chasing and dynamic grasping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrackState:
    """Snapshot of the filtered 3D target state and future intercept prediction."""

    pos_m: np.ndarray        # (3,) filtered current position (m)
    vel_m_s: np.ndarray      # (3,) filtered current velocity (m/s)
    speed_m_s: float         # horizontal speed sqrt(vx^2 + vy^2) (m/s)
    pred_pos_m: np.ndarray   # (3,) latency-compensated intercept position (m)
    age_s: float             # seconds since last valid measurement
    updates: int             # number of accepted measurement updates


class KalmanTracker3D:
    """6-state [x, y, z, vx, vy, vz] Kalman filter with outlier gating & friction damping."""

    def __init__(
        self,
        process_accel_std: float = 0.65,
        meas_std_m: float = 0.008,
        vel_damping_per_s: float = 0.35,
        gate_dist_m: float = 0.14,
        max_speed_m_s: float = 0.80,
    ):
        self.process_accel_std = float(process_accel_std)
        self.meas_std_m = float(meas_std_m)
        self.vel_damping_per_s = float(vel_damping_per_s)
        self.gate_dist_m = float(gate_dist_m)
        self.max_speed_m_s = float(max_speed_m_s)

        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0
        self.R = np.eye(3, dtype=np.float64) * (self.meas_std_m ** 2)

        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.last_t: float | None = None
        self.last_meas_t: float | None = None
        self.updates: int = 0
        self._consecutive_rejects: int = 0

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def reset(self) -> None:
        self.x = None
        self.P = None
        self.last_t = None
        self.last_meas_t = None
        self.updates = 0
        self._consecutive_rejects = 0

    def _init_state(self, z_m: np.ndarray, t_s: float) -> None:
        self.x = np.zeros(6, dtype=np.float64)
        self.x[:3] = z_m
        self.P = np.diag([
            self.meas_std_m ** 2,
            self.meas_std_m ** 2,
            self.meas_std_m ** 2,
            0.25 ** 2,
            0.25 ** 2,
            0.10 ** 2,
        ])
        self.last_t = t_s
        self.last_meas_t = t_s
        self.updates = 1
        self._consecutive_rejects = 0

    def predict(self, t_s: float) -> None:
        """Advance state and covariance to timestamp `t_s`."""
        if self.x is None or self.P is None or self.last_t is None:
            return
        dt = float(t_s - self.last_t)
        if dt <= 1e-6:
            return
        dt = min(dt, 0.5)

        damp = float(np.exp(-self.vel_damping_per_s * dt))
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        F[3, 3] = F[4, 4] = F[5, 5] = damp

        # Discrete white-noise acceleration process covariance
        q = self.process_accel_std ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = 0.25 * dt4 * q
            Q[i, i + 3] = Q[i + 3, i] = 0.5 * dt3 * q
            Q[i + 3, i + 3] = dt2 * q

        self.x = F @ self.x
        # Clamp unrealistic velocity spikes
        spd = float(np.linalg.norm(self.x[3:6]))
        if spd > self.max_speed_m_s:
            self.x[3:6] *= self.max_speed_m_s / spd
        self.P = F @ self.P @ F.T + Q
        self.last_t = t_s

    def update(self, z_m: np.ndarray, t_s: float) -> bool:
        """Incorporate a 3D position measurement (m) at timestamp `t_s`.

        Returns True if accepted, False if rejected as a single-frame outlier.
        """
        z = np.asarray(z_m, dtype=np.float64).reshape(3)
        if not self.initialized:
            self._init_state(z, t_s)
            return True

        self.predict(t_s)
        assert self.x is not None and self.P is not None

        innov = z - self.x[:3]
        err_m = float(np.linalg.norm(innov))
        # Outlier gate: reject 1-2 frame stereo glitches, but re-lock if object truly teleported
        if err_m > self.gate_dist_m:
            self._consecutive_rejects += 1
            if self._consecutive_rejects >= 3:
                self._init_state(z, t_s)
                return True
            return False

        self._consecutive_rejects = 0
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        I = np.eye(6, dtype=np.float64)
        # Joseph form for numerical stability
        IKH = I - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T
        self.last_meas_t = t_s
        self.updates += 1
        return True

    def get_state(
        self,
        t_s: float,
        lead_time_s: float = 0.15,
        max_lead_shift_m: float = 0.10,
    ) -> TrackState | None:
        """Return filtered state and damped-velocity future intercept point."""
        if not self.initialized:
            return None
        self.predict(t_s)
        assert self.x is not None and self.last_meas_t is not None

        pos = self.x[:3].copy()
        vel = self.x[3:6].copy()
        # Analytical integral of exp(-c * u) over [0, lead_time_s]
        c = self.vel_damping_per_s
        eff_dt = (1.0 - float(np.exp(-c * lead_time_s))) / c if c > 1e-6 else lead_time_s
        shift = vel * eff_dt
        # Keep Z prediction conservative (object rolls on desk plane)
        shift[2] = 0.0
        shift_norm = float(np.linalg.norm(shift[:2]))
        if shift_norm > max_lead_shift_m:
            shift[:2] *= max_lead_shift_m / shift_norm

        return TrackState(
            pos_m=pos,
            vel_m_s=vel,
            speed_m_s=float(np.hypot(vel[0], vel[1])),
            pred_pos_m=pos + shift,
            age_s=max(0.0, float(t_s - self.last_meas_t)),
            updates=self.updates,
        )
