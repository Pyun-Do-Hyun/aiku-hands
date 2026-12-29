"""Markerless white A4 paper-tray 3D anchor detector for camera-pose invariance.

Detects the fixed white rectangular paper tray on the dark desk in both ZED-M
stereo eyes, extracts its 4 ordered corners in 3D camera coordinates, and
enables real-time online camera-shift compensation (`T_ref <- T_now`) whenever
the overhead camera stand is bumped or rotated.
"""

from __future__ import annotations

import cv2
import numpy as np

from aiku_hands.perception.orange_detector import ZedStereoConfig, split_stereo_frame


def _order_corners_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D corner points consistently: top-left, top-right, bottom-right, bottom-left."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).reshape(-1)
    tl = p[np.argmin(s)]
    br = p[np.argmax(s)]
    tr = p[np.argmin(d)]
    bl = p[np.argmax(d)]
    return np.stack([tl, tr, br, bl], axis=0)


def detect_tray_corners_2d(
    bgr: np.ndarray,
    min_area_px: float = 3000.0,
    max_area_px: float = 250000.0,
) -> np.ndarray | None:
    """Detect the 4 ordered 2D corners (4, 2) of the white A4 paper tray in a BGR image."""
    h, w = bgr.shape[:2]
    # Ignore bright white partition walls touching the outer image border by masking a small margin
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # White paper: high lightness, low saturation (neutral white/gray)
    mask = ((lab[:, :, 0] >= 155) & (hsv[:, :, 1] <= 65)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box: np.ndarray | None = None
    best_score = -1.0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if not (min_area_px <= area <= max_area_px):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Skip white walls/dividers touching the image boundary
        if x <= 3 or y <= 3 or (x + bw) >= (w - 3) or (y + bh) >= (h - 3):
            continue
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        if rw < 30 or rh < 30:
            continue
        rect_area = float(rw * rh)
        rectangularity = area / max(rect_area, 1.0)
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        # A4 folded tray has aspect ~1.2..2.2 and high rectangularity (>0.72)
        if rectangularity < 0.70 or aspect > 2.8:
            continue
        score = area * rectangularity
        if score > best_score:
            best_score = score
            box = cv2.boxPoints(rect)
            best_box = _order_corners_tl_tr_br_bl(box)

    return best_box


def detect_tray_corners_3d(
    stereo_bgr: np.ndarray,
    stereo_cfg: ZedStereoConfig | None = None,
) -> np.ndarray | None:
    """Triangulate the 4 ordered 3D corners (4, 3) of the white A4 tray in camera frame (m)."""
    stereo_cfg = stereo_cfg or ZedStereoConfig()
    left_bgr, right_bgr = split_stereo_frame(stereo_bgr, rotate_deg=stereo_cfg.rotate_deg)
    c_l = detect_tray_corners_2d(left_bgr)
    c_r = detect_tray_corners_2d(right_bgr)
    if c_l is None or c_r is None:
        return None

    eye_h, eye_w = left_bgr.shape[:2]
    fx = stereo_cfg.focal_length_px(eye_w)
    cx, cy = eye_w / 2.0, eye_h / 2.0

    pts_3d = np.zeros((4, 3), dtype=np.float64)
    for k in range(4):
        ul, vl = float(c_l[k, 0]), float(c_l[k, 1])
        ur, vr = float(c_r[k, 0]), float(c_r[k, 1])
        if abs(vl - vr) > 25.0:
            return None
        disp = ul - ur
        if disp < 15.0 or disp > 350.0:
            return None
        z_m = (fx * stereo_cfg.baseline_m) / disp
        if not (0.25 <= z_m <= 1.20):
            return None
        x_m = ((ul - cx) * z_m) / fx
        y_m = ((vl - cy) * z_m) / fx
        pts_3d[k] = [x_m, y_m, z_m]
    return pts_3d
