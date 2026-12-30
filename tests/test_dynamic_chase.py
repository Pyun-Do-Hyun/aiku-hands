"""Unit tests for 3D Kalman rolling-object tracker and dual grasp verifier."""

from __future__ import annotations

import cv2
import numpy as np

from aiku_hands.control.grasp_verifier import DualGraspVerifier
from aiku_hands.control.kalman_tracker import KalmanTracker3D


def test_kalman_tracker_estimates_rolling_velocity_and_intercept():
    kf = KalmanTracker3D(vel_damping_per_s=0.0, meas_std_m=0.004)
    rng = np.random.default_rng(7)
    v_true = np.array([0.12, -0.06, 0.0], dtype=np.float64)  # 13.4 cm/s rolling ball
    p0 = np.array([-0.10, -0.20, 0.048], dtype=np.float64)

    t = 0.0
    for step in range(25):
        t = step * (1.0 / 30.0)
        p_true = p0 + v_true * t
        meas = p_true + rng.normal(0.0, 0.002, size=3)
        assert kf.update(meas, t)

    st = kf.get_state(t, lead_time_s=0.20)
    assert st is not None
    # Velocity estimated within 2 cm/s
    assert np.linalg.norm(st.vel_m_s[:2] - v_true[:2]) < 0.025
    # Predicted intercept 0.2s ahead within 1 cm of true future position
    p_future_true = p0 + v_true * (t + 0.20)
    assert np.linalg.norm(st.pred_pos_m[:2] - p_future_true[:2]) < 0.012


def test_kalman_tracker_rejects_single_frame_outlier():
    kf = KalmanTracker3D(gate_dist_m=0.12)
    p = np.array([0.0, -0.22, 0.05])
    assert kf.update(p, 0.0)
    assert kf.update(p + np.array([0.002, 0.0, 0.0]), 0.033)
    # Sudden 30 cm stereo glitch should be rejected
    assert not kf.update(p + np.array([0.30, 0.0, 0.0]), 0.066)
    st = kf.get_state(0.066)
    assert st is not None
    assert np.linalg.norm(st.pos_m - p) < 0.02


def test_dual_grasp_verifier_fusion_cases():
    verifier = DualGraspVerifier(empty_jaw_max=8.5, min_held_radius_px=40.0)

    # Synthetic wrist frame with a large centered orange (held)
    held_img = np.full((480, 640, 3), (30, 30, 30), dtype=np.uint8)
    cv2.circle(held_img, (320, 260), 75, (30, 125, 240), -1)
    empty_img = np.full((480, 640, 3), (30, 30, 30), dtype=np.uint8)

    # Case 1: Both encoder (22.0) and wrist vision confirm grasp
    r1 = verifier.verify(22.0, held_img)
    assert r1.grasped and r1.encoder_ok and r1.wrist_ok

    # Case 2: Both empty (jaw closed to 3.0, empty wrist)
    r2 = verifier.verify(3.0, empty_img)
    assert (not r2.grasped) and (not r2.encoder_ok) and (not r2.wrist_ok)

    # Case 3: Jaw fully closed (3.5) even though orange is visible below on desk -> MISSED
    r3 = verifier.verify(3.5, held_img)
    assert not r3.grasped

    # Case 4: Encoder-only fallback (no wrist camera)
    r4 = verifier.verify(24.0, None)
    assert r4.grasped and r4.wrist_ok is None
    r5 = verifier.verify(4.0, None)
    assert not r5.grasped
