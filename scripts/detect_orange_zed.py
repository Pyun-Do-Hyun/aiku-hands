#!/usr/bin/env python3
"""Detect oranges in 3D from a ZED-M stereo frame using LAB/HSV + Canny edge circle fitting.

Examples:
    # Offline test on a saved 2560x720 stereo frame
    python -B scripts/detect_orange_zed.py --image /tmp/zed_stereo_test.png --out /tmp/zed_det.jpg

    # Live 1-frame capture from ZED-M on HANDS PC (does not touch any robot motors)
    python -B scripts/detect_orange_zed.py \
        --device /dev/v4l/by-id/usb-Technologies__Inc._ZED-M-video-index0 \
        --out /tmp/zed_det.jpg --json-out /tmp/zed_det.json

    # Simulate dark lighting (0.4x brightness) to verify illumination robustness
    python -B scripts/detect_orange_zed.py --image /tmp/zed_stereo_test.png --brightness 0.4 --out /tmp/zed_dark.jpg
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in _sys.path:
    _sys.path.insert(0, str(REPO_ROOT / "src"))

from aiku_hands.perception.orange_detector import (  # noqa: E402
    DetectorConfig,
    ZedStereoConfig,
    detect_oranges_stereo_3d,
    draw_stereo_debug,
)


def capture_zed_stereo(device: str, width: int = 2560, height: int = 720, warmup: int = 8) -> np.ndarray:
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ok, frame = False, None
    for _ in range(warmup):
        ok, frame = cap.read()
        time.sleep(0.05)
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to capture stereo frame from {device}")
    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="Path to a saved 2560x720 side-by-side stereo PNG/JPG")
    src.add_argument("--device", type=str, help="V4L2 device path for ZED-M (e.g. /dev/video2)")
    ap.add_argument("--rotate", type=int, default=180, choices=[0, 180], help="Camera mount rotation (deg)")
    ap.add_argument("--hfov", type=float, default=85.0, help="Horizontal FOV per eye (deg)")
    ap.add_argument("--baseline", type=float, default=0.063, help="Stereo baseline in meters (ZED-M = 0.063)")
    ap.add_argument("--edge-mode", default="chroma", choices=["chroma", "gray"],
                    help="Edge source: chroma (shadow-invariant LAB a/b) or gray")
    ap.add_argument("--brightness", type=float, default=1.0, help="Optional synthetic brightness multiplier")
    ap.add_argument("--out", type=Path, default=None, help="Output path for annotated debug JPG/PNG")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON path for 3D detections")
    a = ap.parse_args()

    if a.image is not None:
        frame = cv2.imread(str(a.image), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {a.image}")
    else:
        frame = capture_zed_stereo(a.device)

    if a.brightness != 1.0:
        frame = np.clip(frame.astype(np.float32) * a.brightness, 0, 255).astype(np.uint8)

    stereo_cfg = ZedStereoConfig(baseline_m=a.baseline, hfov_deg=a.hfov, rotate_deg=a.rotate)
    det_cfg = DetectorConfig(edge_mode=a.edge_mode)
    matches, debug = detect_oranges_stereo_3d(frame, stereo_cfg=stereo_cfg, det_cfg=det_cfg)

    print(
        f"[orange_zed] frame={frame.shape} left_2d={len(debug['left_dets'])} "
        f"right_2d={len(debug['right_dets'])} matched_3d={len(matches)} fx={debug['fx_px']:.1f}px"
    )
    for i, m in enumerate(matches, start=1):
        print(
            f"  #{i}: X={m.x_m*100:+6.1f}cm Y={m.y_m*100:+6.1f}cm Z={m.z_m*100:5.1f}cm | "
            f"uL={m.left.u:.1f} vL={m.left.v:.1f} disp={m.disparity_px:.1f}px "
            f"r={m.left.radius_px:.1f}px edge={m.left.edge_score:.2f} ({m.left.method})"
        )

    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        vis = draw_stereo_debug(matches, debug)
        cv2.imwrite(str(a.out), vis)
        print(f"[orange_zed] saved debug image -> {a.out}")

    if a.json_out is not None:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stereo_cfg": {"baseline_m": a.baseline, "hfov_deg": a.hfov, "rotate_deg": a.rotate},
            "brightness": a.brightness,
            "n_left_2d": len(debug["left_dets"]),
            "n_right_2d": len(debug["right_dets"]),
            "matches_3d": [m.to_dict() for m in matches],
        }
        a.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[orange_zed] saved json -> {a.json_out}")

    return 0


if __name__ == "__main__":
    _sys.exit(main())
