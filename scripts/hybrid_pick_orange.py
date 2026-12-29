#!/usr/bin/env python3
"""Track A 3-stage hybrid pick-and-place for SO-101:
  Stage 1: Front ZED-M shadow-invariant LAB Canny 3D orange detection
  Stage 2: Hand-Eye transform (cam -> base) + damped least-squares top-down IK
  Stage 3: Optional wrist-camera visual servoing for final XY centering -> grasp -> place

SAFETY:
  - Runs in `--dry-run` mode by default (prints targets & IK solutions, moves NOTHING).
  - `--live` requires typing 'yes', uses slow velocity-limited interpolation
    (`--max-vel`), clamps joint limits, and disables torque cleanly on Ctrl-C.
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

from aiku_hands.control.hand_eye import HandEyeCalibration, fit_rigid_transform
from aiku_hands.control.so101_kinematics import SO101Kinematics
from aiku_hands.perception.orange_detector import (
    DetectorConfig,
    ZedStereoConfig,
    detect_oranges_stereo_3d,
)
from aiku_hands.perception.tray_detector import detect_tray_corners_3d
from aiku_hands.perception.wrist_detector import WristOrangeDetector

JOINT_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

# Safe folded rest pose (clear of ZED-M view) and high transit pose (~18 cm above desk)
REST_POSE = np.array([27.3, -95.0, 92.0, 65.0, 0.0, 50.0], dtype=np.float64)
HIGH_TRANSIT_POSE = np.array([0.0, -35.0, 20.0, 75.0, 0.0, 65.0], dtype=np.float64)


def _connect_follower(port: str, robot_id: str, live: bool):
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        cfg = SO101FollowerConfig(port=port, id=robot_id, use_degrees=False)
        robot = SO101Follower(cfg)
    except ImportError:
        from lerobot.robots.so_follower import SOFollower, SOFollowerConfig
        cfg = SOFollowerConfig(port=port, id=robot_id, use_degrees=False)
        robot = SOFollower(cfg)
    robot.connect(calibrate=False)
    if not live:
        robot.bus.disable_torque()
    return robot


def _read_joints6(robot) -> np.ndarray:
    obs = robot.get_observation()
    return np.array([float(obs[k]) for k in JOINT_KEYS], dtype=np.float64)


def _send_joints6(robot, targets_6: np.ndarray) -> None:
    clamped = targets_6.copy()
    clamped[:5] = np.clip(clamped[:5], -98.0, 98.0)
    clamped[5] = np.clip(clamped[5], 0.0, 100.0)
    action = {k: float(v) for k, v in zip(JOINT_KEYS, clamped)}
    robot.send_action(action)


def _move_smooth(
    robot,
    target_6: np.ndarray,
    max_vel: float = 35.0,
    ctrl_hz: float = 30.0,
) -> None:
    """Linearly interpolate from current joints to `target_6` capped at `max_vel` units/s."""
    cur = _read_joints6(robot)
    diff = target_6 - cur
    max_delta = float(np.max(np.abs(diff)))
    if max_delta < 0.5:
        _send_joints6(robot, target_6)
        return
    duration = max(max_delta / max_vel, 0.2)
    steps = max(int(np.ceil(duration * ctrl_hz)), 1)
    dt = duration / steps
    for s in range(1, steps + 1):
        alpha = s / steps
        cmd = cur + alpha * diff
        _send_joints6(robot, cmd)
        time.sleep(dt)


def _detect_orange_and_tray_median(
    cap: cv2.VideoCapture,
    stereo_cfg: ZedStereoConfig,
    det_cfg: DetectorConfig,
    n_samples: int = 7,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    for _ in range(4):
        cap.grab()
    pts = []
    trays = []
    t0 = time.monotonic()
    while len(pts) < n_samples and (time.monotonic() - t0) < 4.0:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        dets, _ = detect_oranges_stereo_3d(frame, stereo_cfg=stereo_cfg, det_cfg=det_cfg)
        dets = [d for d in dets if 0.25 <= d.z_m <= 1.05]
        if dets:
            best = max(dets, key=lambda d: d.left.radius_px)
            pts.append([best.x_m, best.y_m, best.z_m])
        tc = detect_tray_corners_3d(frame, stereo_cfg=stereo_cfg)
        if tc is not None:
            trays.append(tc)
    orange_med = np.median(np.asarray(pts, dtype=np.float64), axis=0) if len(pts) >= 3 else None
    tray_med = np.median(np.asarray(trays, dtype=np.float64), axis=0) if len(trays) >= 3 else None
    return orange_med, tray_med


def main() -> int:
    ap = argparse.ArgumentParser(description="Hybrid 3-stage SO-101 orange pick-and-place")
    ap.add_argument("--calib", required=True, help="Path to hand_eye_zed_so101.json")
    ap.add_argument(
        "--front",
        default="/dev/v4l/by-id/usb-Technologies__Inc._ZED-M-video-index0",
        help="ZED-M V4L2 device",
    )
    ap.add_argument(
        "--wrist",
        default="/dev/v4l/by-id/usb-3.0_USB_Camera_3.0_USB_Camera-video-index0",
        help="Wrist V4L2 device",
    )
    ap.add_argument(
        "--port",
        default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D16071021-if00",
        help="SO-101 follower serial port",
    )
    ap.add_argument("--robot-id", default="so101_follower")
    ap.add_argument("--pregrasp-dz", type=float, default=0.11, help="Hover height above orange (m)")
    ap.add_argument("--grasp-dz", type=float, default=-0.008, help="Grasp height offset relative to orange center (m)")
    ap.add_argument("--lift-dz", type=float, default=0.12, help="Lift height after grasp (m)")
    ap.add_argument("--open-grip", type=float, default=65.0, help="Gripper open command [0..100]")
    ap.add_argument("--close-grip", type=float, default=2.0, help="Gripper close command [0..100]")
    ap.add_argument("--max-vel", type=float, default=35.0, help="Max joint speed (units/s)")
    ap.add_argument("--use-wrist-servo", action="store_true", help="Enable Stage 3 wrist-camera XY refinement")
    ap.add_argument("--wrist-gain-m", type=float, default=0.025, help="Max XY nudge per wrist servo step (m)")
    ap.add_argument("--track-tray", action="store_true", default=True, help="Auto-compensate camera movement using A4 tray anchor")
    ap.add_argument("--no-track-tray", action="store_false", dest="track_tray")
    ap.add_argument("--live", action="store_true", help="Actually actuate motors (default: dry-run)")
    args = ap.parse_args()

    cal = HandEyeCalibration.load(Path(args.calib))
    kin = SO101Kinematics(use_world_root=False)
    stereo_cfg = ZedStereoConfig(rotate_deg=180)
    det_cfg = DetectorConfig(edge_mode="chroma")
    wrist_det = WristOrangeDetector()

    print(f"[calib] Loaded {args.calib} ({cal.n_points} pts, RMSE={cal.rmse_m*1000:.2f} mm)")
    if cal.plate_base_m is not None:
        pb = cal.plate_base_m
        print(f"[calib] Plate target: ({pb[0]*100:+.2f}, {pb[1]*100:+.2f}, {pb[2]*100:+.2f}) cm")

    cap_front = cv2.VideoCapture(args.front, cv2.CAP_V4L2)
    cap_front.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap_front.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
    cap_front.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap_front.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(6):
        cap_front.read()
        time.sleep(0.03)
    if not cap_front.isOpened():
        print(f"ERROR: Could not open ZED-M {args.front}")
        return 1

    cap_wrist = None
    if args.use_wrist_servo:
        cap_wrist = cv2.VideoCapture(args.wrist, cv2.CAP_V4L2)
        cap_wrist.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap_wrist.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap_wrist.set(cv2.CAP_PROP_FPS, 60)

    robot = _connect_follower(args.port, args.robot_id, live=args.live)

    try:
        # Stage 1: ZED-M 3D detection (+ online markerless A4 tray anchor compensation)
        p_cam, tray_now = _detect_orange_and_tray_median(cap_front, stereo_cfg, det_cfg)
        if p_cam is None:
            print("[Stage 1] 오렌지가 감지되지 않았습니다.")
            return 1
        p_cam_used = p_cam
        if args.track_tray and cal.tray_corners_cam_m is not None and tray_now is not None:
            t_comp = fit_rigid_transform(tray_now, cal.tray_corners_cam_m)
            # Only apply if tray shape matched cleanly (RMSE < 18mm)
            if t_comp.rmse_m < 0.018:
                p_cam_used = t_comp.cam_to_base(p_cam)
                delta_cm = float(np.linalg.norm(p_cam_used - p_cam) * 100.0)
                angle_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(t_comp.R) - 1.0) / 2.0, -1.0, 1.0))))
                print(
                    f"[TrayAnchor] A4 그릇 기준 실시간 카메라 보정 적용! "
                    f"(회전 Δ={angle_deg:.1f}°, 좌표 보정={delta_cm:.2f}cm, fit_rmse={t_comp.rmse_m*1000:.1f}mm)"
                )
            else:
                print(f"[TrayAnchor] WARN: 그릇 매칭 오차 큼 ({t_comp.rmse_m*1000:.1f}mm) -> 기본 캘리브레이션 사용")
        p_base = cal.cam_to_base(p_cam_used)
        print(
            f"[Stage 1] Orange cam=({p_cam[0]*100:+.2f}, {p_cam[1]*100:+.2f}, {p_cam[2]*100:+.2f}) cm "
            f"-> base=({p_base[0]*100:+.2f}, {p_base[1]*100:+.2f}, {p_base[2]*100:+.2f}) cm"
        )

        # Stage 2: Solve IK for pre-grasp, grasp, lift, and place
        cur6 = _read_joints6(robot)
        pre_pos = p_base + np.array([0.0, 0.0, args.pregrasp_dz])
        grasp_pos = p_base + np.array([0.0, 0.0, args.grasp_dz])
        lift_pos = p_base + np.array([0.0, 0.0, args.lift_dz])

        ik_pre = kin.ik_topdown(pre_pos, q_init_units=cur6[:5])
        ik_grasp = kin.ik_topdown(grasp_pos, q_init_units=ik_pre.units)
        ik_lift = kin.ik_topdown(lift_pos, q_init_units=ik_grasp.units)

        print(f"[Stage 2] Pre-grasp IK : err={ik_pre.pos_err_m*1000:.2f}mm tilt={ik_pre.tilt_deg:.1f}deg units={np.round(ik_pre.units, 1).tolist()}")
        print(f"[Stage 2] Grasp IK     : err={ik_grasp.pos_err_m*1000:.2f}mm tilt={ik_grasp.tilt_deg:.1f}deg units={np.round(ik_grasp.units, 1).tolist()}")
        print(f"[Stage 2] Lift IK      : err={ik_lift.pos_err_m*1000:.2f}mm tilt={ik_lift.tilt_deg:.1f}deg")

        if ik_pre.pos_err_m > 0.025 or ik_grasp.pos_err_m > 0.012:
            print("ERROR: IK가 수렴하지 않았습니다 (작업 반경 밖). 안전을 위해 중단합니다.")
            return 1

        ik_plate_hi = ik_plate_lo = None
        if cal.plate_base_m is not None:
            plate_hi = cal.plate_base_m + np.array([0.0, 0.0, args.lift_dz])
            plate_lo = cal.plate_base_m + np.array([0.0, 0.0, 0.025])
            ik_plate_hi = kin.ik_topdown(plate_hi, q_init_units=ik_lift.units)
            ik_plate_lo = kin.ik_topdown(plate_lo, q_init_units=ik_plate_hi.units)
            print(f"[Stage 2] Plate IK     : hi_err={ik_plate_hi.pos_err_m*1000:.2f}mm lo_err={ik_plate_lo.pos_err_m*1000:.2f}mm")

        if not args.live:
            print("\n[DRY-RUN] 모터는 움직이지 않았습니다. 실제 구동하려면 --live 옵션을 추가하세요.")
            return 0

        confirm = input("\n⚠️  LIVE 실행: 12V 스위치 손 닿는 곳에 두고 작업 공간 비웠나요? 'yes' 입력: ").strip()
        if confirm != "yes":
            print("취소되었습니다.")
            return 0

        # Execute sequence: lift high first so arm never sweeps across the desk and knocks the orange
        print("[LIVE] 0) 상공 안전 경유 자세로 먼저 상승 (책상/오렌지 충돌 방지)...")
        transit = HIGH_TRANSIT_POSE.copy()
        transit[0] = float(ik_pre.units[0])  # pre-align shoulder_pan toward target while high
        transit[5] = float(args.open_grip)
        _move_smooth(robot, transit, max_vel=args.max_vel)

        print("[LIVE] 1) Pre-grasp 상공 이동 (그리퍼 열기)...")
        _move_smooth(robot, np.append(ik_pre.units, args.open_grip), max_vel=args.max_vel)

        # Stage 3: Optional wrist-camera visual servoing refinement
        refined_xy = grasp_pos.copy()
        if args.use_wrist_servo and cap_wrist is not None and cap_wrist.isOpened():
            print("[LIVE] 2) Stage 3 손목 카메라 중심 미세 정렬...")
            for step in range(3):
                for _ in range(3):
                    cap_wrist.grab()
                ok, wframe = cap_wrist.read()
                if not ok or wframe is None:
                    break
                wframe = cv2.rotate(wframe, cv2.ROTATE_180)
                wdet = wrist_det.detect(wframe)
                if step == 0:
                    dbg = wframe.copy()
                    h_w, w_w = dbg.shape[:2]
                    cv2.drawMarker(
                        dbg,
                        (int(w_w * wrist_det.target_cx_frac), int(h_w * wrist_det.target_cy_frac)),
                        (0, 255, 0),
                        cv2.MARKER_CROSS,
                        24,
                        2,
                    )
                    if wdet is not None:
                        cv2.circle(dbg, (int(wdet.cx), int(wdet.cy)), int(wdet.radius_px), (0, 0, 255), 2)
                    cv2.imwrite("/tmp/wrist_step1.jpg", dbg)
                if wdet is None:
                    print(f"  [wrist step {step+1}] 오렌지 미감지 -> ZED-M 좌표 유지")
                    break
                print(f"  [wrist step {step+1}] cx={wdet.cx:.1f} cy={wdet.cy:.1f} dx={wdet.dx_norm:+.3f}, dy={wdet.dy_norm:+.3f}, r={wdet.radius_px:.1f}px")
                # Ignore detections touching the extreme frame edge (likely wrong object / background)
                if abs(wdet.dx_norm) > 0.85 or abs(wdet.dy_norm) > 0.85:
                    print("  [wrist] 프레임 끝단 감지(배경/오탐 가능) -> ZED-M 좌표 유지")
                    break
                if abs(wdet.dx_norm) < 0.06 and abs(wdet.dy_norm) < 0.06:
                    print("  [wrist] 정중앙 정렬 완료!")
                    break
                # Map wrist image axes (horizontal -> base X, vertical -> base Y) rotated by shoulder_pan
                pan_rad = float(kin.units_to_rad(_read_joints6(robot)[:5])[0])
                local_x = float(np.clip(-wdet.dx_norm * args.wrist_gain_m, -0.02, 0.02))
                local_y = float(np.clip(-wdet.dy_norm * args.wrist_gain_m, -0.02, 0.02))
                c_p, s_p = float(np.cos(pan_rad)), float(np.sin(pan_rad))
                refined_xy[0] += c_p * local_x - s_p * local_y
                refined_xy[1] += s_p * local_x + c_p * local_y
                ik_ref = kin.ik_topdown(
                    np.array([refined_xy[0], refined_xy[1], pre_pos[2]]),
                    q_init_units=_read_joints6(robot)[:5],
                )
                if ik_ref.pos_err_m < 0.025:
                    _move_smooth(robot, np.append(ik_ref.units, args.open_grip), max_vel=args.max_vel * 0.7)
            ik_grasp = kin.ik_topdown(refined_xy, q_init_units=_read_joints6(robot)[:5])

        print("[LIVE] 3) 수직 하강...")
        _move_smooth(robot, np.append(ik_grasp.units, args.open_grip), max_vel=args.max_vel * 0.6)

        print("[LIVE] 4) 그리퍼 닫기 (파지)...")
        _move_smooth(robot, np.append(ik_grasp.units, args.close_grip), max_vel=args.max_vel)
        time.sleep(0.3)

        print("[LIVE] 5) 수직 상승...")
        _move_smooth(robot, np.append(ik_lift.units, args.close_grip), max_vel=args.max_vel)

        if (
            ik_plate_hi is not None
            and ik_plate_lo is not None
            and ik_plate_hi.pos_err_m < 0.035
            and ik_plate_lo.pos_err_m < 0.035
        ):
            print("[LIVE] 6) 그릇 위로 이동 -> 내려놓기...")
            _move_smooth(robot, np.append(ik_plate_hi.units, args.close_grip), max_vel=args.max_vel)
            _move_smooth(robot, np.append(ik_plate_lo.units, args.close_grip), max_vel=args.max_vel * 0.7)
            _move_smooth(robot, np.append(ik_plate_lo.units, args.open_grip), max_vel=args.max_vel)
            time.sleep(0.25)
            _move_smooth(robot, np.append(ik_plate_hi.units, args.open_grip), max_vel=args.max_vel)

        print("[LIVE] 7) 초기 대기 자세로 복귀...")
        _move_smooth(robot, REST_POSE, max_vel=args.max_vel)
        print("[DONE] 사이클 완료!")
        return 0
    finally:
        cap_front.release()
        if cap_wrist is not None:
            cap_wrist.release()
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
