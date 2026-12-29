"""Pure-NumPy forward and inverse kinematics for the SO-101 5-DoF arm.

Uses the verified LeIsaac 0.4.0 joint frames, tip offset (`c_local`), and motor/USD
joint limits from `src/aiku_hands/inference/so101_fk.json`.

Coordinate convention (when `use_world_root=False`, default for real-robot control):
  - Origin is at the SO-101 robot base frame (`root = I_4`).
  - `+Z` is vertically up from the desk.
  - At rest/grasp poses, the gripper tip (`c_local = [0.016, 0.005, -0.086]` m)
    extends along `-Z` of the 5th link frame, so a top-down grasp corresponds to
    aligning the 5th frame's `+Z` axis with base `+Z` (`[0, 0, 1]`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_FK_JSON = Path(__file__).resolve().parents[1] / "inference" / "so101_fk.json"


@dataclass(frozen=True)
class IKResult:
    """Result of a damped least-squares inverse kinematics solve."""

    units: np.ndarray        # (5,) arm joint targets in lerobot units [-100, 100]
    pos_m: np.ndarray        # (3,) achieved grasp tip position (m)
    pos_err_m: float         # Euclidean position error (m)
    tilt_deg: float          # Angle between gripper approach axis and vertical down (deg)
    converged: bool
    iterations: int


def _rot_matrix(axis: str, angle_rad: float) -> np.ndarray:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    R = np.eye(4, dtype=np.float64)
    if axis == "X":
        R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, -s, s, c
    elif axis == "Y":
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    elif axis == "Z":
        R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
    else:
        raise ValueError(f"Unsupported axis: {axis}")
    return R


class SO101Kinematics:
    """Pure-NumPy FK and damped-least-squares IK for the SO-101 arm."""

    def __init__(self, fk_json: Path = DEFAULT_FK_JSON, use_world_root: bool = False):
        d = json.loads(Path(fk_json).read_text(encoding="utf-8"))
        self.X0 = [np.asarray(c["X0"], dtype=np.float64) for c in d["chain"]]
        self.X1_inv = [np.asarray(c["X1_inv"], dtype=np.float64) for c in d["chain"]]
        self.axes = [str(c["axis"]) for c in d["chain"]]
        self.signs = [float(c["sign"]) for c in d["chain"]]
        self.c_local = np.asarray(d["c_local"], dtype=np.float64)
        self.world_root = np.asarray(d["root"], dtype=np.float64)
        self.root = self.world_root if use_world_root else np.eye(4, dtype=np.float64)
        self.usd_limits_deg = np.asarray(d["usd_limits_deg"], dtype=np.float64)[:5]
        self.motor_limits = np.asarray(d["motor_limits"], dtype=np.float64)[:5]
        self.check = d.get("check", [])

    def units_to_rad(self, units_5: np.ndarray) -> np.ndarray:
        """Convert 5 arm joint values in lerobot units [-100, 100] to radians."""
        u = np.asarray(units_5, dtype=np.float64)
        m = self.motor_limits
        d = self.usd_limits_deg
        deg = (u - m[:, 0]) / (m[:, 1] - m[:, 0]) * (d[:, 1] - d[:, 0]) + d[:, 0]
        return np.deg2rad(deg)

    def rad_to_units(self, q_rad_5: np.ndarray) -> np.ndarray:
        """Convert 5 arm joint angles in radians to lerobot units [-100, 100]."""
        deg = np.rad2deg(np.asarray(q_rad_5, dtype=np.float64))
        m = self.motor_limits
        d = self.usd_limits_deg
        return (deg - d[:, 0]) / (d[:, 1] - d[:, 0]) * (m[:, 1] - m[:, 0]) + m[:, 0]

    def fk_rad(self, q_rad_5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute grasp-tip position (3,) in metres and end-effector rotation (3, 3)."""
        q = np.asarray(q_rad_5, dtype=np.float64)
        T = self.root.copy()
        for j in range(5):
            T = T @ self.X0[j] @ _rot_matrix(self.axes[j], self.signs[j] * float(q[j])) @ self.X1_inv[j]
        pos = T[:3, 3] + T[:3, :3] @ self.c_local
        return pos, T[:3, :3].copy()

    def fk(self, units_5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute grasp-tip position (3,) and rotation (3, 3) from lerobot units."""
        return self.fk_rad(self.units_to_rad(units_5))

    def _residual_and_jacobian(
        self,
        q_rad: np.ndarray,
        target_pos: np.ndarray,
        topdown_weight: float,
        roll_target_rad: float,
        roll_weight: float,
        align_yaw_weight: float = 0.0,
        eps: float = 1e-5,
    ) -> tuple[np.ndarray, np.ndarray]:
        pos, R = self.fk_rad(q_rad)
        # Gripper tip extends along -Z of link 5 (c_local_z = -0.086 m).
        # Top-down grasp => link 5 +Z axis aligns with base +Z ([0, 0, 1]).
        z_axis = R[:, 2]
        r_pos = pos - target_pos
        r_ori = topdown_weight * np.array([z_axis[0], z_axis[1], z_axis[2] - 1.0], dtype=np.float64)
        if align_yaw_weight > 0.0:
            # Keep gripper jaw X-axis aligned with base +X ([1, 0, 0]) regardless of shoulder_pan
            x_axis = R[:, 0]
            r_roll = align_yaw_weight * np.array([x_axis[1]], dtype=np.float64)
        else:
            r_roll = roll_weight * np.array([q_rad[4] - roll_target_rad], dtype=np.float64)
        r0 = np.concatenate([r_pos, r_ori, r_roll])

        J = np.zeros((len(r0), 5), dtype=np.float64)
        for j in range(5):
            qp = q_rad.copy()
            qp[j] += eps
            pos_p, R_p = self.fk_rad(qp)
            zp = R_p[:, 2]
            if align_yaw_weight > 0.0:
                r_roll_p = align_yaw_weight * np.array([R_p[1, 0]], dtype=np.float64)
            else:
                r_roll_p = roll_weight * np.array([qp[4] - roll_target_rad], dtype=np.float64)
            rp = np.concatenate([
                pos_p - target_pos,
                topdown_weight * np.array([zp[0], zp[1], zp[2] - 1.0], dtype=np.float64),
                r_roll_p,
            ])
            J[:, j] = (rp - r0) / eps
        return r0, J

    def ik_topdown(
        self,
        target_pos_m: np.ndarray,
        q_init_units: np.ndarray | None = None,
        topdown_weight: float = 0.06,
        wrist_roll_units: float = 0.0,
        roll_weight: float = 0.02,
        align_yaw: bool = False,
        damping: float = 1e-2,
        max_iter: int = 80,
        pos_tol_m: float = 1.5e-3,
        limit_margin_units: float = 3.0,
    ) -> IKResult:
        """Solve damped least-squares IK for a top-down grasp at `target_pos_m`.

        Tries `q_init_units` first and falls back to neutral seeds if needed.
        """
        target = np.asarray(target_pos_m, dtype=np.float64).reshape(3)
        u_lo = self.motor_limits[:, 0] + limit_margin_units
        u_hi = self.motor_limits[:, 1] - limit_margin_units
        q_lo = self.units_to_rad(u_lo)
        q_hi = self.units_to_rad(u_hi)
        roll_target_rad = float(self.units_to_rad(np.array([0, 0, 0, 0, wrist_roll_units], dtype=np.float64))[4])

        seeds: list[np.ndarray] = []
        if q_init_units is not None:
            seeds.append(np.clip(self.units_to_rad(q_init_units), q_lo, q_hi))
        # Neutral workspace seeds (looking forward/down in front of base)
        seeds.extend([
            np.clip(self.units_to_rad(np.array([0.0, -20.0, 40.0, 50.0, wrist_roll_units])), q_lo, q_hi),
            np.clip(self.units_to_rad(np.array([0.0, 10.0, 20.0, 60.0, wrist_roll_units])), q_lo, q_hi),
            np.clip(self.units_to_rad(np.array([30.0, -10.0, 30.0, 55.0, wrist_roll_units])), q_lo, q_hi),
            np.clip(self.units_to_rad(np.array([-30.0, -10.0, 30.0, 55.0, wrist_roll_units])), q_lo, q_hi),
        ])

        yaw_w = 0.04 if align_yaw else 0.0
        best: IKResult | None = None
        for seed in seeds:
            q = seed.copy()
            lam = damping
            iters = 0
            for it in range(1, max_iter + 1):
                iters = it
                r, J = self._residual_and_jacobian(q, target, topdown_weight, roll_target_rad, roll_weight, yaw_w)
                pos_err = float(np.linalg.norm(r[:3]))
                if pos_err < pos_tol_m and it >= 8:
                    break
                # Damped Gauss-Newton step: (J^T J + lam I) dq = -J^T r
                H = J.T @ J + lam * np.eye(5, dtype=np.float64)
                g = J.T @ r
                dq = -np.linalg.solve(H, g)
                # Cap step size for stability
                max_step = float(np.max(np.abs(dq)))
                if max_step > 0.35:
                    dq *= 0.35 / max_step
                q_new = np.clip(q + dq, q_lo, q_hi)
                r_new, _ = self._residual_and_jacobian(q_new, target, topdown_weight, roll_target_rad, roll_weight, yaw_w)
                if float(np.dot(r_new, r_new)) < float(np.dot(r, r)):
                    q = q_new
                    lam = max(lam * 0.7, 1e-4)
                else:
                    lam = min(lam * 2.5, 10.0)

            pos, R = self.fk_rad(q)
            pos_err = float(np.linalg.norm(pos - target))
            z_dot = float(np.clip(R[2, 2], -1.0, 1.0))
            tilt_deg = float(np.rad2deg(np.arccos(z_dot)))
            res = IKResult(
                units=self.rad_to_units(q),
                pos_m=pos,
                pos_err_m=pos_err,
                tilt_deg=tilt_deg,
                converged=pos_err <= 5e-3,
                iterations=iters,
            )
            if best is None or res.pos_err_m < best.pos_err_m:
                best = res
            if best.pos_err_m <= pos_tol_m:
                break

        assert best is not None
        return best
