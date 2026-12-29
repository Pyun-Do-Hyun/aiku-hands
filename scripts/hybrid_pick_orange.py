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


def _detect_oranges_and_tray(
    cap: cv2.VideoCapture,
    stereo_cfg: ZedStereoConfig,
    det_cfg: DetectorConfig,
    n_samples: int = 7,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Detect all visible oranges (clustered across frames) and A4 tray 3D corners."""
    for _ in range(4):
        cap.grab()
    frame_dets: list[list[np.ndarray]] = []
    trays: list[np.ndarray] = []
    t0 = time.monotonic()
    while len(frame_dets) < n_samples and (time.monotonic() - t0) < 3.5:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        dets, _ = detect_oranges_stereo_3d(frame, stereo_cfg=stereo_cfg, det_cfg=det_cfg)
        dets = [d for d in dets if 0.25 <= d.z_m <= 1.05]
        frame_dets.append([np.array([d.x_m, d.y_m, d.z_m], dtype=np.float64) for d in dets])
        tc = detect_tray_corners_3d(frame, stereo_cfg=stereo_cfg)
        if tc is not None:
            trays.append(tc)

    tray_med = np.median(np.asarray(trays, dtype=np.float64), axis=0) if len(trays) >= 3 else None

    # Simple spatial clustering (5 cm radius) to merge detections of the same orange across frames
    clusters: list[list[np.ndarray]] = []
    for dets_in_frame in frame_dets:
        for p in dets_in_frame:
            placed = False
            for cl in clusters:
                if float(np.linalg.norm(p - cl[0])) < 0.05:
                    cl.append(p)
                    placed = True
                    break
            if not placed:
                clusters.append([p])

    # Keep only oranges seen consistently in at least 3 frames
    oranges = [np.median(np.asarray(cl, dtype=np.float64), axis=0) for cl in clusters if len(cl) >= 3]
    return oranges, tray_med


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
    ap.add_argument("--open-grip", type=float, default=80.0, help="Gripper open command [0..100]")
    ap.add_argument("--close-grip", type=float, default=2.0, help="Gripper close command [0..100]")
    ap.add_argument("--max-vel", type=float, default=35.0, help="Max joint speed (units/s)")
    ap.add_argument("--use-wrist-servo", action="store_true", help="Enable Stage 3 wrist-camera XY refinement")
    ap.add_argument("--wrist-gain-m", type=float, default=0.025, help="Max XY nudge per wrist servo step (m)")
    ap.add_argument("--track-tray", action="store_true", default=True, help="Auto-compensate camera movement using A4 tray anchor")
    ap.add_argument("--no-track-tray", action="store_false", dest="track_tray")
    ap.add_argument("--desk-z-min", type=float, default=0.040, help="Min allowed orange base Z (m) to reject planar tilt noise")
    ap.add_argument("--desk-z-max", type=float, default=0.056, help="Max allowed orange base Z (m) to reject planar tilt noise")
    ap.add_argument("--tray-radius-m", type=float, default=0.085, help="XY radius around plate center treated as already placed (m)")
    ap.add_argument("--loop", action="store_true", help="Continuously pick all remaining oranges & auto-retry dropped ones")
    ap.add_argument("--repeat", type=int, default=0, help="Interactive benchmark mode: wait for Enter between N trials")
    ap.add_argument("--max-attempts", type=int, default=10, help="Max pick attempts in --loop mode")
    ap.add_argument("--cube", action="store_true", help="Widen orange/red-orange color thresholds for glossy/stickered cubes")
    ap.add_argument("--live", action="store_true", help="Actually actuate motors (default: dry-run)")
    args = ap.parse_args()

    cal = HandEyeCalibration.load(Path(args.calib))
    kin = SO101Kinematics(use_world_root=False)
    stereo_cfg = ZedStereoConfig(rotate_deg=180)
    if args.cube:
        # Color-agnostic high-saturation mode: detects ANY colored cube face
        # (orange/yellow/red/green/blue) on the black desk & fuses 3x3 sticker gaps.
        det_cfg = DetectorConfig(
            edge_mode="chroma",
            hsv_h_min=0,
            hsv_h_max=179,
            hsv_s_min=95,
            hsv_v_min=55,
            min_area_px=220.0,
            min_circularity=0.35,
        )
    else:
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
        if args.live:
            if args.repeat > 0:
                mode_str = f"반복 실험 모드 ({args.repeat}회, 시행마다 Enter)"
            elif args.loop:
                mode_str = f"연속 수거 & 자동 복구 (최대 {args.max_attempts}회)"
            else:
                mode_str = "1회 파지"
            confirm = input(f"\n⚠️  LIVE 실행 [{mode_str}]: 12V 스위치 손 닿는 곳에 두고 공간 비웠나요? 'yes' 입력: ").strip()
            if confirm != "yes":
                print("취소되었습니다.")
                return 0

        max_runs = args.repeat if args.repeat > 0 else (args.max_attempts if args.loop else 1)
        for attempt in range(1, max_runs + 1):
            if args.repeat > 0:
                ans = input(f"\n================ [반복 {attempt}/{max_runs}] 물체 놓고 [Enter] (종료='q'): ").strip().lower()
                if ans == "q":
                    break
            elif args.loop:
                print(f"\n================ [시도 {attempt}/{max_runs}] 책상 스캔 중... ================")

            # Stage 1: ZED-M 3D detection (+ online markerless A4 tray anchor compensation)
            oranges_cam, tray_now = _detect_oranges_and_tray(cap_front, stereo_cfg, det_cfg)
            if not oranges_cam:
                if args.repeat > 0:
                    print("[Stage 1] 물체가 감지되지 않았습니다. 위치 확인 후 다음 시행으로 진행합니다.")
                    continue
                if args.loop and attempt > 1:
                    print("[SUCCESS] 책상에 남은 오렌지가 없습니다! 모든 수거 완료!")
                    return 0
                print("[Stage 1] 오렌지가 감지되지 않았습니다.")
                return 1

            t_comp = None
            if args.track_tray and cal.tray_corners_cam_m is not None and tray_now is not None:
                tc_fit = fit_rigid_transform(tray_now, cal.tray_corners_cam_m)
                if tc_fit.rmse_m < 0.018:
                    t_comp = tc_fit
                    angle_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(t_comp.R) - 1.0) / 2.0, -1.0, 1.0))))
                    print(f"[TrayAnchor] 실시간 카메라 보정 적용 (회전 Δ={angle_deg:.1f}°, fit_rmse={t_comp.rmse_m*1000:.1f}mm)")
                else:
                    print(f"[TrayAnchor] WARN: 그릇 매칭 오차 큼 ({tc_fit.rmse_m*1000:.1f}mm) -> 기본 캘리브레이션 사용")

            # Convert all detected oranges to robot base frame and filter out ones already in the A4 tray
            candidates: list[tuple[np.ndarray, np.ndarray]] = []
            for p_cam in oranges_cam:
                p_cam_used = t_comp.cam_to_base(p_cam) if t_comp is not None else p_cam
                p_base = cal.cam_to_base(p_cam_used).copy()
                # Reject out-of-desk height outliers (e.g. floor/chair far below desk) before clamping
                z_raw = float(p_base[2])
                if not (-0.04 <= z_raw <= 0.16):
                    print(f"  [Skip] 책상 높이 밖 오탐 제외 (Z={z_raw*100:+.1f}cm)")
                    continue
                # Clamp Z to physical desk-object height to eliminate planar tray-anchor tilt amplification
                p_base[2] = float(np.clip(z_raw, args.desk_z_min, args.desk_z_max))
                if abs(p_base[2] - z_raw) > 0.002:
                    print(f"  [Z-Clamp] Z 보정: {z_raw*100:+.2f}cm -> {p_base[2]*100:+.2f}cm")
                # Ignore detections outside the robot's reachable desk workspace
                if not (-0.25 <= p_base[0] <= 0.25 and -0.36 <= p_base[1] <= -0.08):
                    print(f"  [Skip] 작업 공간 밖 물체 제외: base=({p_base[0]*100:+.1f}, {p_base[1]*100:+.1f}) cm")
                    continue
                if cal.plate_base_m is not None:
                    xy_to_plate = float(np.linalg.norm(p_base[:2] - cal.plate_base_m[:2]))
                    if xy_to_plate < args.tray_radius_m:
                        print(f"  [Skip] 그릇 안 오렌지 제외 (그릇 중심 거리 {xy_to_plate*100:.1f}cm)")
                        continue
                candidates.append((p_cam, p_base))

            if not candidates:
                if args.repeat > 0:
                    print(f"[Stage 1] 그릇 바깥에 감지된 물체가 없습니다. 위치 확인 후 다시 시도하세요.")
                    continue
                print(f"[SUCCESS] 감지된 모든 오렌지({len(oranges_cam)}개)가 이미 A4 그릇 안에 있습니다! 완료!")
                return 0

            # Pick the closest reachable orange to the robot base
            candidates.sort(key=lambda pair: float(np.linalg.norm(pair[1][:2])))
            p_cam, p_base = candidates[0]
            print(
                f"[Stage 1] 남은 오렌지 {len(candidates)}개 -> 타겟 선택: "
                f"base=({p_base[0]*100:+.2f}, {p_base[1]*100:+.2f}, {p_base[2]*100:+.2f}) cm"
            )

            # Stage 2: Solve IK for pre-grasp, grasp, lift, and place
            cur6 = _read_joints6(robot)
            pre_pos = p_base + np.array([0.0, 0.0, args.pregrasp_dz])
            grasp_pos = p_base + np.array([0.0, 0.0, args.grasp_dz])
            lift_pos = p_base + np.array([0.0, 0.0, args.lift_dz])

            ik_pre = kin.ik_topdown(pre_pos, q_init_units=cur6[:5], align_yaw=args.cube)
            ik_grasp = kin.ik_topdown(grasp_pos, q_init_units=ik_pre.units, align_yaw=args.cube)
            ik_lift = kin.ik_topdown(lift_pos, q_init_units=ik_grasp.units, align_yaw=args.cube)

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

            # Execute sequence: lift high first so arm never sweeps across the desk and knocks the orange
            print("[LIVE] 0) 상공 안전 경유 자세로 먼저 상승 (책상/오렌지 충돌 방지)...")
            transit = HIGH_TRANSIT_POSE.copy()
            transit[0] = float(ik_pre.units[0])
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
                    if abs(wdet.dx_norm) > 0.85 or abs(wdet.dy_norm) > 0.85:
                        print("  [wrist] 프레임 끝단 감지(배경/오탐 가능) -> ZED-M 좌표 유지")
                        break
                    if abs(wdet.dx_norm) < 0.06 and abs(wdet.dy_norm) < 0.06:
                        print("  [wrist] 정중앙 정렬 완료!")
                        break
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
            if args.loop:
                time.sleep(0.4)  # Let camera settle before re-scanning for remaining / dropped oranges

        print("[DONE] 사이클 완료!")
        return 0
    finally:
        cap_front.release()
        if cap_wrist is not None:
            cap_wrist.release()
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
