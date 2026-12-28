"""Unit tests for ZED-M stereo + Canny edge precision orange detector."""

from __future__ import annotations

import math

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from aiku_hands.perception.orange_detector import (
    DetectorConfig,
    ZedStereoConfig,
    detect_oranges_2d,
    detect_oranges_stereo_3d,
    fit_circle_least_squares,
    split_stereo_frame,
)


def _make_synthetic_stereo(
    true_xyz_m: tuple[float, float, float],
    radius_px: int = 34,
    eye_w: int = 1280,
    eye_h: int = 720,
    stereo_cfg: ZedStereoConfig = ZedStereoConfig(baseline_m=0.063, hfov_deg=85.0, rotate_deg=180),
    brightness: float = 1.0,
) -> np.ndarray:
    """Render a synthetic orange sphere on a dark desk in both eyes, then pack with mount rotation."""
    fx = stereo_cfg.focal_length_px(eye_w)
    cx, cy = eye_w / 2.0, eye_h / 2.0
    tx, ty, tz = true_xyz_m
    u_l = cx + fx * tx / tz
    v_l = cy + fx * ty / tz
    disp = fx * stereo_cfg.baseline_m / tz
    u_r = u_l - disp

    left = np.full((eye_h, eye_w, 3), (38, 36, 35), dtype=np.uint8)
    right = np.full((eye_h, eye_w, 3), (38, 36, 35), dtype=np.uint8)
    # Bright orange BGR = (25, 115, 235)
    cv2.circle(left, (int(round(u_l)), int(round(v_l))), radius_px, (25, 115, 235), -1, lineType=cv2.LINE_AA)
    cv2.circle(right, (int(round(u_r)), int(round(v_l))), radius_px, (25, 115, 235), -1, lineType=cv2.LINE_AA)

    if brightness != 1.0:
        left = np.clip(left.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
        right = np.clip(right.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

    if stereo_cfg.rotate_deg == 180:
        raw_l = cv2.rotate(right, cv2.ROTATE_180)
        raw_r = cv2.rotate(left, cv2.ROTATE_180)
        return np.hstack([raw_l, raw_r])
    return np.hstack([left, right])


def test_fit_circle_least_squares_exact():
    angles = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    xs = 123.4 + 27.5 * np.cos(angles)
    ys = 88.2 + 27.5 * np.sin(angles)
    fit = fit_circle_least_squares(xs, ys)
    assert fit is not None
    cx, cy, r = fit
    assert abs(cx - 123.4) < 1e-3
    assert abs(cy - 88.2) < 1e-3
    assert abs(r - 27.5) < 1e-3


def test_split_stereo_frame_180_swaps_eyes():
    eye_l = np.zeros((10, 20, 3), dtype=np.uint8)
    eye_r = np.full((10, 20, 3), 255, dtype=np.uint8)
    stereo = np.hstack([eye_l, eye_r])
    out_l, out_r = split_stereo_frame(stereo, rotate_deg=180)
    assert out_l.mean() == 255.0
    assert out_r.mean() == 0.0


@pytest.mark.parametrize("brightness", [1.0, 0.45])
def test_stereo_3d_localization_and_lighting_robustness(brightness: float):
    stereo_cfg = ZedStereoConfig(baseline_m=0.063, hfov_deg=85.0, rotate_deg=180)
    true_xyz = (0.08, -0.05, 0.55)
    stereo = _make_synthetic_stereo(true_xyz, radius_px=34, stereo_cfg=stereo_cfg, brightness=brightness)

    matches, _ = detect_oranges_stereo_3d(stereo, stereo_cfg=stereo_cfg, det_cfg=DetectorConfig())
    assert len(matches) == 1
    m = matches[0]
    assert m.left.method == "canny_circle"
    assert abs(m.x_m - true_xyz[0]) < 0.012
    assert abs(m.y_m - true_xyz[1]) < 0.012
    assert abs(m.z_m - true_xyz[2]) < 0.025


def test_2d_ignores_non_orange_background():
    img = np.full((480, 640, 3), (40, 40, 40), dtype=np.uint8)
    cv2.circle(img, (200, 200), 30, (220, 80, 30), -1)  # blue circle
    cv2.circle(img, (400, 240), 30, (40, 200, 40), -1)  # green circle
    dets = detect_oranges_2d(img)
    assert dets == []
