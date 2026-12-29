"""Illumination-robust orange 2D/3D detector combining LAB/HSV segmentation, Canny edge
circle refinement, and ZED Mini (ZED-M) side-by-side stereo depth triangulation.

Designed for real-world SO-101 lighting robustness experiments without modifying
existing ACT policy or evaluation code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class ZedStereoConfig:
    """Geometry for a ZED Mini side-by-side stereo stream (e.g. 2560x720)."""

    baseline_m: float = 0.063  # ZED Mini official baseline: 63 mm
    hfov_deg: float = 85.0     # Matches real_rollout.py --front_hfov 85.0
    rotate_deg: int = 180      # 0 or 180; 180 swaps L/R eyes so disparity stays positive

    def focal_length_px(self, eye_width: int) -> float:
        return float(eye_width) / (2.0 * math.tan(math.radians(self.hfov_deg) / 2.0))


@dataclass(frozen=True)
class DetectorConfig:
    """Color + Canny edge circle-refinement thresholds."""

    clahe_clip: float = 2.5
    clahe_grid: int = 8
    # HSV thresholds (OpenCV H in 0..179) covering orange to warm yellow-orange
    hsv_h_min: int = 2
    hsv_h_max: int = 26
    hsv_s_min: int = 75
    hsv_v_min: int = 40
    # CIE-LAB chrominance thresholds (a: green->red, b: blue->yellow; neutral=128)
    lab_a_min: int = 136
    lab_b_min: int = 142
    # Candidate contour geometry filters
    min_area_px: float = 180.0
    max_area_px: float = 45000.0
    min_circularity: float = 0.42
    min_radius_px: float = 8.0
    max_radius_px: float = 120.0
    # Canny edge circle refinement
    edge_mode: str = "chroma"  # "chroma" (shadow-invariant LAB a/b) or "gray"
    roi_pad_px: int = 12
    edge_band_px: int = 7
    min_edge_points: int = 18
    # Stereo matching constraints
    max_epipolar_err_px: float = 14.0
    min_disparity_px: float = 8.0
    max_disparity_px: float = 420.0
    max_radius_diff_ratio: float = 0.35


@dataclass(frozen=True)
class OrangeDetection2D:
    u: float
    v: float
    radius_px: float
    area_px: float
    circularity: float
    edge_score: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    method: str  # "canny_circle" or "contour_fallback"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OrangeDetection3D:
    left: OrangeDetection2D
    right: OrangeDetection2D
    disparity_px: float
    x_m: float
    y_m: float
    z_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "disparity_px": round(self.disparity_px, 2),
            "x_m": round(self.x_m, 4),
            "y_m": round(self.y_m, 4),
            "z_m": round(self.z_m, 4),
        }


def split_stereo_frame(
    stereo_bgr: np.ndarray, rotate_deg: int = 180
) -> tuple[np.ndarray, np.ndarray]:
    """Split a side-by-side stereo frame (H, 2*W, 3) into rectified-order (left, right).

    When the camera is mounted upside down (rotate_deg == 180), rotating each eye by 180 deg
    swaps physical left and right, so the raw right half becomes the viewer's left eye.
    """
    if stereo_bgr.ndim != 3 or stereo_bgr.shape[1] < 2:
        raise ValueError(f"Expected Hx(2W)x3 stereo BGR image, got {stereo_bgr.shape}")
    mid = stereo_bgr.shape[1] // 2
    raw_left = stereo_bgr[:, :mid]
    raw_right = stereo_bgr[:, mid : 2 * mid]
    if rotate_deg == 0:
        return raw_left.copy(), raw_right.copy()
    if rotate_deg == 180:
        return cv2.rotate(raw_right, cv2.ROTATE_180), cv2.rotate(raw_left, cv2.ROTATE_180)
    raise ValueError(f"Unsupported stereo rotate_deg={rotate_deg}; expected 0 or 180")


def fit_circle_least_squares(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic Kasa least-squares circle fit on 2D edge coordinates (xs, ys)."""
    if len(xs) < 3:
        return None
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    a = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank < 3:
        return None
    cx, cy, c0 = sol
    r_sq = c0 + cx * cx + cy * cy
    if r_sq <= 1e-6 or not math.isfinite(r_sq):
        return None
    return float(cx), float(cy), float(math.sqrt(r_sq))


def _normalize_illumination(bgr: np.ndarray, cfg: DetectorConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply CLAHE on the LAB luminance channel to stabilize detection under lighting shifts."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(cfg.clahe_grid, cfg.clahe_grid))
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    bgr_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    hsv_eq = cv2.cvtColor(bgr_eq, cv2.COLOR_BGR2HSV)
    return bgr_eq, hsv_eq, lab_eq


def _orange_mask(hsv_eq: np.ndarray, lab_eq: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    if cfg.hsv_h_min == 0 and cfg.hsv_h_max >= 179:
        # Color-agnostic high-saturation mode (e.g. multi-color cube on dark desk):
        # fuse 3x3 Rubik's grid lines with close FIRST, then remove tiny specks with open.
        mask = cv2.inRange(
            hsv_eq,
            np.array([0, cfg.hsv_s_min, cfg.hsv_v_min], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        return mask

    hsv_mask = cv2.inRange(
        hsv_eq,
        np.array([cfg.hsv_h_min, cfg.hsv_s_min, cfg.hsv_v_min], dtype=np.uint8),
        np.array([cfg.hsv_h_max, 255, 255], dtype=np.uint8),
    )
    lab_mask = cv2.inRange(
        lab_eq,
        np.array([25, cfg.lab_a_min, cfg.lab_b_min], dtype=np.uint8),
        np.array([255, 255, 255], dtype=np.uint8),
    )
    mask = cv2.bitwise_and(hsv_mask, lab_mask)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return mask


def detect_oranges_2d(
    bgr: np.ndarray,
    cfg: DetectorConfig | None = None,
    return_debug: bool = False,
) -> list[OrangeDetection2D] | tuple[list[OrangeDetection2D], dict[str, np.ndarray]]:
    """Detect oranges in a single BGR image using LAB/HSV ROI + Canny edge circle fitting."""
    cfg = cfg or DetectorConfig()
    h_img, w_img = bgr.shape[:2]
    bgr_eq, hsv_eq, lab_eq = _normalize_illumination(bgr, cfg)
    mask = _orange_mask(hsv_eq, lab_eq, cfg)

    if cfg.edge_mode == "chroma":
        # Shadow-invariant chrominance map: shadows alter L, not LAB (a, b) chrominance.
        _, a_ch, b_ch = cv2.split(lab_eq)
        edge_src = cv2.addWeighted(a_ch, 0.6, b_ch, 0.4, 0)
    elif cfg.edge_mode == "gray":
        edge_src = cv2.cvtColor(bgr_eq, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported edge_mode={cfg.edge_mode!r}; expected 'chroma' or 'gray'")

    blur = cv2.GaussianBlur(edge_src, (5, 5), 1.2)
    edges_full = np.zeros_like(edge_src)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[OrangeDetection2D] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < cfg.min_area_px or area > cfg.max_area_px:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-6:
            continue
        circularity = 4.0 * math.pi * area / (perim * perim)
        if circularity < cfg.min_circularity:
            continue

        (cx0, cy0), r0 = cv2.minEnclosingCircle(cnt)
        if r0 < cfg.min_radius_px or r0 > cfg.max_radius_px:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        x0 = max(0, x - cfg.roi_pad_px)
        y0 = max(0, y - cfg.roi_pad_px)
        x1 = min(w_img, x + bw + cfg.roi_pad_px)
        y1 = min(h_img, y + bh + cfg.roi_pad_px)

        roi_blur = blur[y0:y1, x0:x1]
        if cfg.edge_mode == "chroma":
            # Chrominance gradient across orange-vs-background boundary is sharp and shadow-free
            span = max(20.0, float(np.percentile(roi_blur, 98) - np.percentile(roi_blur, 5)))
            lo = max(12, int(0.28 * span))
            hi = max(lo + 20, int(0.75 * span))
        else:
            # Auto-scaled Canny thresholds around ROI median intensity
            med = float(np.median(roi_blur))
            lo = max(15, int(0.45 * med))
            hi = max(lo + 25, int(1.15 * med))
        roi_edges = cv2.Canny(roi_blur, lo, hi)

        # Restrict edges to a narrow band around the color contour perimeter
        cnt_local = cnt - np.array([[[x0, y0]]], dtype=cnt.dtype)
        band = np.zeros_like(roi_edges)
        cv2.drawContours(band, [cnt_local], -1, 255, thickness=max(3, 2 * cfg.edge_band_px))
        ring_edges = cv2.bitwise_and(roi_edges, band)
        edges_full[y0:y1, x0:x1] = cv2.bitwise_or(edges_full[y0:y1, x0:x1], ring_edges)

        ey, ex = np.nonzero(ring_edges)
        u, v, rad = float(cx0), float(cy0), float(r0)
        method = "contour_fallback"
        edge_score = 0.0

        if len(ex) >= cfg.min_edge_points:
            fit = fit_circle_least_squares(ex + x0, ey + y0)
            if fit is not None:
                fu, fv, fr = fit
                # Sanity check: refined circle must stay close to color contour
                center_shift = math.hypot(fu - cx0, fv - cy0)
                if (
                    cfg.min_radius_px <= fr <= cfg.max_radius_px
                    and center_shift <= max(6.0, 0.45 * r0)
                    and 0.65 * r0 <= fr <= 1.35 * r0
                ):
                    dists = np.abs(np.hypot((ex + x0) - fu, (ey + y0) - fv) - fr)
                    inliers = float(np.mean(dists <= 2.5))
                    if inliers >= 0.45:
                        u, v, rad = fu, fv, fr
                        edge_score = inliers
                        method = "canny_circle"

        detections.append(
            OrangeDetection2D(
                u=u,
                v=v,
                radius_px=rad,
                area_px=area,
                circularity=circularity,
                edge_score=edge_score,
                bbox=(x, y, bw, bh),
                method=method,
            )
        )

    detections.sort(key=lambda d: (d.area_px, d.edge_score), reverse=True)
    if return_debug:
        return detections, {"mask": mask, "edges": edges_full, "bgr_eq": bgr_eq}
    return detections


def detect_oranges_stereo_3d(
    stereo_bgr: np.ndarray,
    stereo_cfg: ZedStereoConfig | None = None,
    det_cfg: DetectorConfig | None = None,
) -> tuple[list[OrangeDetection3D], dict[str, Any]]:
    """Detect oranges in both eyes of a ZED-M stereo frame and triangulate 3D positions."""
    stereo_cfg = stereo_cfg or ZedStereoConfig()
    det_cfg = det_cfg or DetectorConfig()

    left_bgr, right_bgr = split_stereo_frame(stereo_bgr, rotate_deg=stereo_cfg.rotate_deg)
    left_dets, left_dbg = detect_oranges_2d(left_bgr, det_cfg, return_debug=True)
    right_dets, right_dbg = detect_oranges_2d(right_bgr, det_cfg, return_debug=True)

    eye_h, eye_w = left_bgr.shape[:2]
    fx = stereo_cfg.focal_length_px(eye_w)
    cx, cy = eye_w / 2.0, eye_h / 2.0

    used_right: set[int] = set()
    matches: list[OrangeDetection3D] = []

    for ld in left_dets:
        best_idx = -1
        best_cost = float("inf")
        for idx, rd in enumerate(right_dets):
            if idx in used_right:
                continue
            epipolar_err = abs(ld.v - rd.v)
            if epipolar_err > det_cfg.max_epipolar_err_px:
                continue
            disp = ld.u - rd.u
            if disp < det_cfg.min_disparity_px or disp > det_cfg.max_disparity_px:
                continue
            rad_diff = abs(ld.radius_px - rd.radius_px) / max(ld.radius_px, rd.radius_px, 1.0)
            if rad_diff > det_cfg.max_radius_diff_ratio:
                continue
            cost = epipolar_err + 25.0 * rad_diff
            if cost < best_cost:
                best_cost = cost
                best_idx = idx

        if best_idx >= 0:
            used_right.add(best_idx)
            rd = right_dets[best_idx]
            disp = ld.u - rd.u
            z_m = (fx * stereo_cfg.baseline_m) / disp
            x_m = ((ld.u - cx) * z_m) / fx
            y_m = ((ld.v - cy) * z_m) / fx
            matches.append(
                OrangeDetection3D(
                    left=ld,
                    right=rd,
                    disparity_px=disp,
                    x_m=x_m,
                    y_m=y_m,
                    z_m=z_m,
                )
            )

    debug = {
        "left_bgr": left_bgr,
        "right_bgr": right_bgr,
        "left_dets": left_dets,
        "right_dets": right_dets,
        "left_edges": left_dbg["edges"],
        "left_mask": left_dbg["mask"],
        "right_edges": right_dbg["edges"],
        "fx_px": fx,
    }
    return matches, debug


def draw_stereo_debug(
    matches: list[OrangeDetection3D],
    debug: dict[str, Any],
) -> np.ndarray:
    """Create a side-by-side visualization: [Left BGR + 3D labels | Left Canny Edges + Mask]."""
    vis = debug["left_bgr"].copy()
    edges = debug["left_edges"]
    # Highlight Canny ring edges in cyan
    vis[edges > 0] = (255, 255, 0)

    # Draw unmatched 2D detections in yellow first
    matched_left = {id(m.left) for m in matches}
    for d in debug["left_dets"]:
        if id(d) not in matched_left:
            cv2.circle(vis, (int(round(d.u)), int(round(d.v))), int(round(d.radius_px)), (0, 220, 255), 2)
            cv2.putText(
                vis,
                f"2D only r={d.radius_px:.1f}",
                (max(4, int(d.u - 35)), max(18, int(d.v - d.radius_px - 6))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

    # Draw 3D stereo-matched oranges in bright green
    for i, m in enumerate(matches, start=1):
        u, v, r = int(round(m.left.u)), int(round(m.left.v)), int(round(m.left.radius_px))
        cv2.circle(vis, (u, v), r, (0, 255, 0), 2)
        cv2.drawMarker(vis, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
        label1 = f"#{i} Z={m.z_m*100:.1f}cm ({m.left.method[:5]})"
        label2 = f"X={m.x_m*100:+.1f} Y={m.y_m*100:+.1f} d={m.disparity_px:.1f}px"
        tx = max(4, min(vis.shape[1] - 250, u - 60))
        ty = max(24, v - r - 24)
        cv2.putText(vis, label1, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, label2, (tx, ty + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Right panel: color mask (orange) + Canny edges (cyan)
    panel_r = np.zeros_like(vis)
    panel_r[debug["left_mask"] > 0] = (0, 120, 255)
    panel_r[edges > 0] = (255, 255, 0)
    cv2.putText(vis, f"ZED-M Left + 3D ({len(matches)} matched)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(panel_r, "LAB/HSV Mask (orange) + Canny Edges (cyan)", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    return np.hstack([vis, panel_r])
