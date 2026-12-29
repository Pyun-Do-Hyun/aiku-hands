"""Eye-to-hand rigid 3D calibration (Kabsch SVD) between ZED-M camera and SO-101 base."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class HandEyeCalibration:
    """Rigid transform mapping 3D points from camera frame to robot base frame.

    p_base = R @ p_cam + t
    """

    R: np.ndarray                 # (3, 3) proper rotation matrix (det = +1)
    t: np.ndarray                 # (3,) translation vector in metres
    rmse_m: float                 # Root-mean-square residual error (m)
    max_err_m: float              # Worst single-point residual error (m)
    per_point_err_m: list[float]  # Residual error (m) for each calibration point
    n_points: int
    mode: str = "affine"                    # "affine" (unrectified stereo) or "rigid" (Kabsch SVD)
    plate_base_m: np.ndarray | None = None  # Optional saved drop target in robot base frame (m)
    tray_corners_cam_m: np.ndarray | None = None  # Optional (4, 3) reference A4 tray corners in cam frame (m)
    created_at: str = ""

    def cam_to_base(self, p_cam: np.ndarray) -> np.ndarray:
        """Transform point(s) (..., 3) from camera frame to robot base frame."""
        p = np.asarray(p_cam, dtype=np.float64)
        return p @ self.R.T + self.t

    def base_to_cam(self, p_base: np.ndarray) -> np.ndarray:
        """Transform point(s) (..., 3) from robot base frame to camera frame."""
        p = np.asarray(p_base, dtype=np.float64)
        R_inv = np.linalg.inv(self.R) if self.mode == "affine" else self.R.T
        return (p - self.t) @ R_inv.T

    def save(self, path: Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": self.mode,
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "rmse_m": float(self.rmse_m),
            "max_err_m": float(self.max_err_m),
            "per_point_err_m": [float(e) for e in self.per_point_err_m],
            "n_points": int(self.n_points),
            "plate_base_m": None if self.plate_base_m is None else self.plate_base_m.tolist(),
            "tray_corners_cam_m": None if self.tray_corners_cam_m is None else self.tray_corners_cam_m.tolist(),
            "created_at": self.created_at or datetime.now(timezone.utc).isoformat(),
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HandEyeCalibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        plate = d.get("plate_base_m")
        tray = d.get("tray_corners_cam_m")
        return cls(
            R=np.asarray(d["R"], dtype=np.float64),
            t=np.asarray(d["t"], dtype=np.float64),
            rmse_m=float(d["rmse_m"]),
            max_err_m=float(d["max_err_m"]),
            per_point_err_m=[float(e) for e in d.get("per_point_err_m", [])],
            n_points=int(d["n_points"]),
            mode=str(d.get("mode", "rigid")),
            plate_base_m=None if plate is None else np.asarray(plate, dtype=np.float64),
            tray_corners_cam_m=None if tray is None else np.asarray(tray, dtype=np.float64),
            created_at=str(d.get("created_at", "")),
        )


def fit_rigid_transform(
    pts_cam: np.ndarray,
    pts_base: np.ndarray,
    plate_base_m: np.ndarray | None = None,
) -> HandEyeCalibration:
    """Solve `p_base ≈ R @ p_cam + t` via Kabsch SVD for N >= 3 point pairs."""
    pc = np.asarray(pts_cam, dtype=np.float64)
    pb = np.asarray(pts_base, dtype=np.float64)
    if pc.ndim != 2 or pc.shape[1] != 3 or pb.shape != pc.shape:
        raise ValueError(f"Expected (N, 3) arrays of equal shape, got {pc.shape} and {pb.shape}")
    n = pc.shape[0]
    if n < 3:
        raise ValueError(f"Need at least 3 non-collinear points, got {n}")

    c_mean = pc.mean(axis=0)
    b_mean = pb.mean(axis=0)
    xc = pc - c_mean
    xb = pb - b_mean

    H = xc.T @ xb
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # Enforce proper rotation (det(R) = +1, no mirror reflection)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = b_mean - R @ c_mean

    pred = pc @ R.T + t
    errs = np.linalg.norm(pred - pb, axis=1)
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    max_err = float(np.max(errs))

    return HandEyeCalibration(
        R=R,
        t=t,
        rmse_m=rmse,
        max_err_m=max_err,
        per_point_err_m=[float(e) for e in errs],
        n_points=n,
        mode="rigid",
        plate_base_m=None if plate_base_m is None else np.asarray(plate_base_m, dtype=np.float64).reshape(3),
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def fit_affine_transform(
    pts_cam: np.ndarray,
    pts_base: np.ndarray,
    plate_base_m: np.ndarray | None = None,
    ridge: float = 1e-6,
) -> HandEyeCalibration:
    """Solve `p_base ≈ A @ p_cam + t` via ridge least-squares for N >= 4 pairs.

    Preferred for raw unrectified V4L2 ZED-M stereo frames because it absorbs
    focal-length scale error and slight stereo disparity bias simultaneously.
    """
    pc = np.asarray(pts_cam, dtype=np.float64)
    pb = np.asarray(pts_base, dtype=np.float64)
    if pc.ndim != 2 or pc.shape[1] != 3 or pb.shape != pc.shape:
        raise ValueError(f"Expected (N, 3) arrays of equal shape, got {pc.shape} and {pb.shape}")
    n = pc.shape[0]
    if n < 4:
        return fit_rigid_transform(pc, pb, plate_base_m=plate_base_m)

    X = np.hstack([pc, np.ones((n, 1), dtype=np.float64)])  # (N, 4)
    reg = np.diag([ridge, ridge, ridge, 0.0])
    W = np.linalg.solve(X.T @ X + reg, X.T @ pb)  # (4, 3)
    A = W[:3, :].T
    t = W[3, :]

    pred = pc @ A.T + t
    errs = np.linalg.norm(pred - pb, axis=1)
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    max_err = float(np.max(errs))

    return HandEyeCalibration(
        R=A,
        t=t,
        rmse_m=rmse,
        max_err_m=max_err,
        per_point_err_m=[float(e) for e in errs],
        n_points=n,
        mode="affine",
        plate_base_m=None if plate_base_m is None else np.asarray(plate_base_m, dtype=np.float64).reshape(3),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
