"""Fast shadow-invariant LAB orange detector for wrist-camera visual servoing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class WristDetection:
    """Detected orange target in the wrist camera frame."""

    cx: float          # Pixel X center
    cy: float          # Pixel Y center
    radius_px: float   # Equivalent circle radius (px)
    dx_norm: float     # (cx - target_cx) / (W / 2), in [-1, 1]
    dy_norm: float     # (cy - target_cy) / (H / 2), in [-1, 1]
    area_px: float     # Mask area (px^2)


class WristOrangeDetector:
    """Detects the closest/largest orange in the 640x480 wrist camera view.

    Uses LAB chrominance (a, b) + HSV saturation so shadows and ring-light
    changes do not shift the detected center.
    """

    def __init__(
        self,
        target_cx_frac: float = 0.50,
        target_cy_frac: float = 0.55,
        min_radius_px: float = 12.0,
        max_radius_px: float = 220.0,
    ):
        self.target_cx_frac = target_cx_frac
        self.target_cy_frac = target_cy_frac
        self.min_radius_px = min_radius_px
        self.max_radius_px = max_radius_px

    def detect(self, bgr: np.ndarray) -> WristDetection | None:
        """Return the largest orange detection in a BGR wrist frame, or None."""
        h, w = bgr.shape[:2]
        blur = cv2.GaussianBlur(bgr, (5, 5), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

        # Shadow-invariant orange mask (matches OrangeDetector thresholds)
        mask_lab = (
            (lab[:, :, 0] >= 30)
            & (lab[:, :, 1] >= 138)
            & (lab[:, :, 2] >= 142)
        )
        hue = hsv[:, :, 0]
        mask_hsv = (
            ((hue <= 28) | (hue >= 170))
            & (hsv[:, :, 1] >= 65)
            & (hsv[:, :, 2] >= 35)
        )
        mask = (mask_lab & mask_hsv).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: WristDetection | None = None
        best_area = 0.0
        target_cx = w * self.target_cx_frac
        target_cy = h * self.target_cy_frac

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < np.pi * (self.min_radius_px ** 2):
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if not (self.min_radius_px <= radius <= self.max_radius_px):
                continue
            # Prefer largest valid orange blob
            if area > best_area:
                best_area = area
                best = WristDetection(
                    cx=float(cx),
                    cy=float(cy),
                    radius_px=float(radius),
                    dx_norm=float((cx - target_cx) / (w * 0.5)),
                    dy_norm=float((cy - target_cy) / (h * 0.5)),
                    area_px=area,
                )
        return best
