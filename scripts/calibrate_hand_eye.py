#!/usr/bin/env python3
"""Interactive 9-grid (3x3) eye-to-hand calibration between ZED-M and SO-101.

Torque stays DISABLED on the follower arm for the entire calibration, so you
simply move the gripper tip by hand onto each orange position.

Workflow for each of the 9 grid points (plus optional elevated point #10):
  1. Place the orange at the prompted grid spot and move the arm out of the
     ZED-M view. Press Enter -> averages N stereo frames for `p_cam`.
  2. Move the white follower gripper tip by hand onto the center of the orange.
     Press Enter -> reads the 5 arm joints -> computes `p_base = fk(q)`.
  3. After all points, fits `p_base = R @ p_cam + t` (Kabsch SVD), prints RMSE
     and per-point errors, lets you drop/re-measure any outlier, and optionally
     records the A4 tray (plate) drop position.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from aiku_hands.control.hand_eye import fit_affine_transform, fit_rigid_transform
from aiku_hands.control.so101_kinematics import SO101Kinematics
from aiku_hands.perception.orange_detector import (
    DetectorConfig,
    ZedStereoConfig,
    detect_oranges_stereo_3d,
)
from aiku_hands.perception.tray_detector import detect_tray_corners_3d

JOINT_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
]

GRID_LABELS_9 = [
    "1/9: 좌상 (Top-Left)",
    "2/9: 중상 (Top-Center)",
    "3/9: 우상 (Top-Right)",
    "4/9: 좌중 (Mid-Left)",
    "5/9: 정중앙 (Center)",
    "6/9: 우중 (Mid-Right)",
    "7/9: 좌하 (Bot-Left)",
    "8/9: 중하 (Bot-Center)",
    "9/9: 우하 (Bot-Right)",
]


def _connect_follower(port: str, robot_id: str):
    """Connect SO-101 follower in normalized lerobot units [-100, 100] with torque OFF."""
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        cfg = SO101FollowerConfig(port=port, id=robot_id, use_degrees=False)
        robot = SO101Follower(cfg)
    except ImportError:
        from lerobot.robots.so_follower import SOFollower, SOFollowerConfig
        cfg = SOFollowerConfig(port=port, id=robot_id, use_degrees=False)
        robot = SOFollower(cfg)
    robot.connect(calibrate=False)
    robot.bus.disable_torque()
    return robot


def _read_arm_units(robot) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([float(obs[k]) for k in JOINT_KEYS], dtype=np.float64)


def _measure_orange_cam(
    cap: cv2.VideoCapture,
    stereo_cfg: ZedStereoConfig,
    det_cfg: DetectorConfig,
    n_samples: int = 10,
    timeout_s: float = 5.0,
) -> np.ndarray | None:
    """Capture `n_samples` ZED-M stereo frames and return median 3D point (m)."""
    pts: list[np.ndarray] = []
    t0 = time.monotonic()
    # Flush stale buffered frames
    for _ in range(4):
        cap.grab()
    while len(pts) < n_samples and (time.monotonic() - t0) < timeout_s:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        dets, _ = detect_oranges_stereo_3d(frame, stereo_cfg=stereo_cfg, det_cfg=det_cfg)
        # Filter to realistic overhead desk depth (25 cm .. 105 cm)
        dets = [d for d in dets if 0.25 <= d.z_m <= 1.05]
        if not dets:
            continue
        # Pick the highest-confidence / largest orange
        best = max(dets, key=lambda d: d.left.radius_px)
        pts.append(np.array([best.x_m, best.y_m, best.z_m], dtype=np.float64))
    if len(pts) < max(3, n_samples // 2):
        return None
    arr = np.asarray(pts, dtype=np.float64)
    med = np.median(arr, axis=0)
    std_mm = np.std(arr, axis=0) * 1000.0
    print(
        f"  [ZED-M] {len(pts)} frames -> "
        f"X={med[0]*100:+.2f}cm Y={med[1]*100:+.2f}cm Z={med[2]*100:+.2f}cm "
        f"(std={std_mm[0]:.1f},{std_mm[1]:.1f},{std_mm[2]:.1f}mm)"
    )
    if float(np.max(std_mm)) > 15.0:
        print("  [WARN] 측정 흔들림이 큽니다 (std > 15mm)! 화면에 다른 주황색 물체나 손이 없는지 확인 후 다시 시도하세요.")
        return None
    return med


def _measure_tray_cam(
    cap: cv2.VideoCapture,
    stereo_cfg: ZedStereoConfig,
    n_samples: int = 8,
    timeout_s: float = 4.0,
) -> np.ndarray | None:
    """Average `n_samples` stereo detections of the fixed white A4 tray's 4 corners (4, 3)."""
    samples: list[np.ndarray] = []
    t0 = time.monotonic()
    for _ in range(4):
        cap.grab()
    while len(samples) < n_samples and (time.monotonic() - t0) < timeout_s:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        corners = detect_tray_corners_3d(frame, stereo_cfg=stereo_cfg)
        if corners is not None:
            samples.append(corners)
    if len(samples) < 3:
        return None
    return np.median(np.asarray(samples, dtype=np.float64), axis=0)


def main() -> int:
    ap = argparse.ArgumentParser(description="9-grid eye-to-hand calibration (ZED-M -> SO-101)")
    ap.add_argument(
        "--front",
        default="/dev/v4l/by-id/usb-Technologies__Inc._ZED-M-video-index0",
        help="ZED-M V4L2 device path",
    )
    ap.add_argument(
        "--port",
        default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D16071021-if00",
        help="SO-101 follower serial port",
    )
    ap.add_argument("--robot-id", default="so101_follower", help="lerobot calibration id")
    ap.add_argument("--n-points", type=int, default=9, help="Number of grid points (default: 9)")
    ap.add_argument("--rotate180", action="store_true", default=True, help="Rotate ZED-M 180 deg")
    ap.add_argument("--no-rotate180", action="store_false", dest="rotate180")
    ap.add_argument("--out", default="hand_eye_zed_so101.json", help="Output calibration JSON path")
    ap.add_argument("--samples", type=int, default=10, help="ZED-M frames averaged per point")
    ap.add_argument("--mode", choices=["affine", "rigid"], default="affine", help="Transform model (default: affine)")
    args = ap.parse_args()
    fit_fn = fit_affine_transform if args.mode == "affine" else fit_rigid_transform

    kin = SO101Kinematics(use_world_root=False)
    stereo_cfg = ZedStereoConfig(rotate_deg=180 if args.rotate180 else 0)
    det_cfg = DetectorConfig(edge_mode="chroma")

    print(f"[init] Opening ZED-M camera: {args.front}")
    cap = cv2.VideoCapture(args.front, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {args.front}")
        return 1
    for _ in range(8):
        ok, _f = cap.read()
        time.sleep(0.03)
    if ok and _f is not None:
        print(f"[init] ZED-M stream shape: {_f.shape}")

    print(f"[init] Connecting SO-101 follower (torque OFF): {args.port}")
    robot = _connect_follower(args.port, args.robot_id)

    pts_cam: list[np.ndarray] = []
    pts_base: list[np.ndarray] = []

    try:
        print("\n=== 9분할 Hand-Eye 캘리브레이션 시작 (모터 토크 OFF: 손으로 자유롭게 이동 가능) ===")
        print("팁: 9점 중 1~2점은 얇은 책/박스 위에 오렌지를 올려 높이(Z)를 다르게 찍으면 3D 정밀도가 더 올라갑니다!\n")

        i = 0
        while i < args.n_points:
            label = GRID_LABELS_9[i] if i < len(GRID_LABELS_9) else f"{i+1}/{args.n_points}"
            print(f"\n--- [{label}] ---")
            cmd = input("  1) 오렌지를 놓고 로봇팔을 화면 밖으로 치운 뒤 [Enter] (다시하기='r', 중단='q'): ").strip().lower()
            if cmd == "q":
                break
            if cmd == "r" and i > 0:
                pts_cam.pop()
                pts_base.pop()
                i -= 1
                continue

            p_cam = _measure_orange_cam(cap, stereo_cfg, det_cfg, n_samples=args.samples)
            if p_cam is None:
                print("  [WARN] 오렌지 감지 실패! 오렌지가 화면 안에 잘 보이는지 확인 후 다시 시도하세요.")
                continue

            cmd2 = input("  2) 흰 팔로워 그리퍼 끝을 오렌지 정중앙에 손으로 갖다 댄 뒤 [Enter] (건너뛰기='s'): ").strip().lower()
            if cmd2 == "s":
                continue
            units = _read_arm_units(robot)
            p_base, _ = kin.fk(units)
            print(
                f"  [SO-101] joints={np.round(units, 1).tolist()} -> "
                f"base=({p_base[0]*100:+.2f}, {p_base[1]*100:+.2f}, {p_base[2]*100:+.2f}) cm"
            )
            pts_cam.append(p_cam)
            pts_base.append(p_base)
            i += 1

            if len(pts_cam) >= 4:
                cal_tmp = fit_fn(np.asarray(pts_cam), np.asarray(pts_base))
                print(
                    f"  [누적 {len(pts_cam)}점] 현재 RMSE = {cal_tmp.rmse_m*1000:.2f} mm "
                    f"(max = {cal_tmp.max_err_m*1000:.2f} mm)"
                )

        if len(pts_cam) < 3:
            print("ERROR: 최소 3점 이상 필요합니다. 저장하지 않고 종료합니다.")
            return 1

        cal = fit_fn(np.asarray(pts_cam), np.asarray(pts_base))
        print("\n=== 캘리브레이션 결과 ===")
        print(f"  총 {cal.n_points}점 | RMSE = {cal.rmse_m*1000:.2f} mm | Max = {cal.max_err_m*1000:.2f} mm")
        for idx, err in enumerate(cal.per_point_err_m):
            flag = "  <-- 오차 큼!" if err > 0.015 else ""
            print(f"  점 #{idx+1}: {err*1000:.2f} mm{flag}")

        # Capture fixed A4 paper tray as a markerless 3D camera-pose anchor
        tray_ref = _measure_tray_cam(cap, stereo_cfg)
        if tray_ref is not None:
            cal.tray_corners_cam_m = tray_ref
            print(f"  [그릇 앵커 저장] A4 그릇 4개 모서리 3D 기준점 저장 완료! (카메라 돌아가도 자동 보정 가능)")
        else:
            print("  [WARN] A4 그릇 4개 모서리를 찾지 못했습니다 (화면에 흰 그릇 전체가 보이는지 확인).")

        # Optional: record A4 tray (plate) drop position
        ans = input("\n[선택] A4 종이 그릇(목표 지점) 위치도 함께 저장할까요? 그릇 중앙 위로 그리퍼를 가져다 두고 [Enter] (건너뛰기='n'): ").strip().lower()
        plate_base = None
        if ans != "n":
            u_plate = _read_arm_units(robot)
            plate_base, _ = kin.fk(u_plate)
            cal.plate_base_m = plate_base
            print(
                f"  [그릇 저장] base=({plate_base[0]*100:+.2f}, "
                f"{plate_base[1]*100:+.2f}, {plate_base[2]*100:+.2f}) cm"
            )

        out_path = Path(args.out)
        cal.save(out_path)
        print(f"\n[DONE] 캘리브레이션 저장 완료: {out_path.resolve()}")
        return 0
    finally:
        cap.release()
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
