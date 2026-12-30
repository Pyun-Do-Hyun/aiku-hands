"""Sensorless dual grasp verification fusing wrist camera vision and gripper encoder.

Because low-cost arms like SO-101 lack tactile or force-torque sensors, we fuse:
  1. Gripper encoder stall check: an empty jaw closes all the way near `close_grip`
     (< `empty_jaw_max`), while holding a 4-6 cm orange/cube stalls the jaw in
     `[held_min, held_max]`.
  2. Wrist camera visual check: after closing and lifting ~4-5 cm, a successfully
     grasped object fills a large centered region in the wrist camera view
     (`radius_px >= min_held_radius_px`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aiku_hands.perception.wrist_detector import WristOrangeDetector


@dataclass(frozen=True)
class GraspCheckResult:
    """Outcome of a dual (vision + encoder) grasp verification check."""

    grasped: bool
    confidence: float
    encoder_ok: bool
    wrist_ok: bool | None
    gripper_pos: float
    wrist_radius_px: float
    reason: str


class DualGraspVerifier:
    """Verifies whether the SO-101 gripper successfully captured the target object."""

    def __init__(
        self,
        empty_jaw_max: float = 8.5,
        held_jaw_max: float = 58.0,
        min_held_radius_px: float = 42.0,
        max_center_offset_norm: float = 0.72,
        wrist_detector: WristOrangeDetector | None = None,
    ):
        self.empty_jaw_max = float(empty_jaw_max)
        self.held_jaw_max = float(held_jaw_max)
        self.min_held_radius_px = float(min_held_radius_px)
        self.max_center_offset_norm = float(max_center_offset_norm)
        self.wrist_detector = wrist_detector or WristOrangeDetector()

    def verify(
        self,
        gripper_pos: float,
        wrist_bgr: np.ndarray | None = None,
    ) -> GraspCheckResult:
        """Fuse gripper encoder reading and optional wrist BGR frame (already rotated 180 deg)."""
        g = float(gripper_pos)
        encoder_ok = self.empty_jaw_max < g <= self.held_jaw_max

        wrist_ok: bool | None = None
        wrist_r = 0.0
        if wrist_bgr is not None:
            det = self.wrist_detector.detect(wrist_bgr)
            if det is not None:
                wrist_r = float(det.radius_px)
                centered = (
                    abs(det.dx_norm) <= self.max_center_offset_norm
                    and abs(det.dy_norm) <= self.max_center_offset_norm
                )
                wrist_ok = (wrist_r >= self.min_held_radius_px) and centered
            else:
                wrist_ok = False

        # Decision fusion
        if wrist_ok is None:
            # Fallback when wrist camera is not connected
            return GraspCheckResult(
                grasped=encoder_ok,
                confidence=0.75 if encoder_ok else 0.85,
                encoder_ok=encoder_ok,
                wrist_ok=None,
                gripper_pos=g,
                wrist_radius_px=0.0,
                reason="encoder_only_held" if encoder_ok else f"empty_jaw (grip={g:.1f})",
            )

        if encoder_ok and wrist_ok:
            return GraspCheckResult(
                grasped=True,
                confidence=0.96,
                encoder_ok=True,
                wrist_ok=True,
                gripper_pos=g,
                wrist_radius_px=wrist_r,
                reason=f"both_confirmed (grip={g:.1f}, r={wrist_r:.0f}px)",
            )
        if not encoder_ok and not wrist_ok:
            return GraspCheckResult(
                grasped=False,
                confidence=0.96,
                encoder_ok=False,
                wrist_ok=False,
                gripper_pos=g,
                wrist_radius_px=wrist_r,
                reason=f"both_empty (grip={g:.1f}, r={wrist_r:.0f}px)",
            )
        if not encoder_ok and wrist_ok:
            # Jaw fully closed -> object is NOT between fingers (probably sitting below on desk)
            return GraspCheckResult(
                grasped=False,
                confidence=0.80,
                encoder_ok=False,
                wrist_ok=True,
                gripper_pos=g,
                wrist_radius_px=wrist_r,
                reason=f"jaw_closed_empty_despite_vision (grip={g:.1f})",
            )
        # encoder_ok and not wrist_ok: object may be partially held or shadowed; treat as uncertain/retry
        return GraspCheckResult(
            grasped=False,
            confidence=0.65,
            encoder_ok=True,
            wrist_ok=False,
            gripper_pos=g,
            wrist_radius_px=wrist_r,
            reason=f"wrist_missing_object (grip={g:.1f}, r={wrist_r:.0f}px)",
        )
