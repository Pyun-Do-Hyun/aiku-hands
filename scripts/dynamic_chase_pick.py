#!/usr/bin/env python3
"""Closed-loop dynamic rolling-object chase, intercept, and dual-verified grasping.

State machine (30 Hz closed-loop):
  1. SCAN   : Locate target outside the A4 tray and initialize 3D KalmanTracker3D.
  2. TRACK  : Continuously track filtered position p(t) + velocity v(t), predict
              latency-compensated intercept p_pred = p + v*tau, and follow above
              the target at `pregrasp_dz` in real time.
  3. DESCEND: When aligned (< `align_tol_m`) and speed < `max_grasp_speed`, descend
              to grasp while still watching ZED-M; if target rolls away mid-descent,
              abort and immediately return to TRACK.
  4. VERIFY : Close gripper, lift +5 cm, and run DualGraspVerifier (wrist camera +
              gripper encoder). If slipped/missed, immediately reopen and return to
              TRACK without wasting a trip to the tray!
  5. PLACE  : Carry verified object to the A4 tray and drop cleanly.

SAFETY:
  - Runs in `--dry-run` mode by default (live Kalman velocity/intercept printout,
    moves NOTHING on the motors).
  - `--live` requires typing 'yes', caps per-tick velocity (`--max-vel`), clamps
    joint limits, and disables torque cleanly on Ctrl-C.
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

from aiku_hands.control.grasp_verifier import DualGraspVerifier
from aiku_hands.control.hand_eye import HandEyeCalibration, fit_rigid_transform
from aiku_hands.control.kalman_tracker import KalmanTracker3D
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
    "gripper.pos",
]

REST_POSE = np.array([27.3, -95.0, 92.0, 65.0, 0.0, 50.0], dtype=np.float64)
HIGH_TRANSIT_POSE = np.array([0.0, -35.0, 20.0, 75.0, 0.0, 80.0], dtype=np.float64)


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
    robot.send_action({k: float(v) for k, v in zip(JOINT_KEYS, clamped)})


def _step_toward(robot, cur6: np.ndarray, target6: np.ndarray, max_step: float) -> np.ndarray:
    """Send one velocity-capped step from `cur6` toward `target6`."""
    diff = target6 - cur6
    peak = float(np.max(np.abs(diff)))
    if peak > max_step and peak > 1e-6:
        cmd = cur6 + diff * (max_step / peak)
    else:
        cmd = target6.copy()
    _send_joints6(robot, cmd)
    return cmd


def _move_smooth(robot, target6: np.ndarray, max_vel: float = 50.0, ctrl_hz: float = 30.0) -> None:
    cur = _read_joints6(robot)
    diff = target6 - cur
    peak = float(np.max(np.abs(diff)))
    if peak < 0.5:
        _send_joints6(robot, target6)
        return
    dur = max(peak / max_vel, 0.15)
    steps = max(int(np.ceil(dur * ctrl_hz)), 1)
    dt = dur / steps
    for s in range(1, steps + 1):
        _send_joints6(robot, cur + (s / steps) * diff)
        time.sleep(dt)


def _detect_target_in_base(
    frame: np.ndarray,
    stereo_cfg: ZedStereoConfig,
    det_cfg: DetectorConfig,
    cal: HandEyeCalibration,
    tray_comp: HandEyeCalibration | None,
    desk_z_min: float,
    desk_z_max: float,
    tray_radius_m: float,
    prev_pos_m: np.ndarray | None = None,
) -> np.ndarray | None:
    """Detect the best valid target outside the A4 tray in a single stereo frame."""
    dets, _ = detect_oranges_stereo_3d(frame, stereo_cfg=stereo_cfg, det_cfg=det_cfg)
    cands: list[np.ndarray] = []
    for d in dets:
        if not (0.25 <= d.z_m <= 1.05):
            continue
        p_cam = np.array([d.x_m, d.y_m, d.z_m], dtype=np.float64)
        p_cam_used = tray_comp.cam_to_base(p_cam) if tray_comp is not None else p_cam
        p_base = cal.cam_to_base(p_cam_used).copy()
        if not (-0.04 <= p_base[2] <= 0.16):
            continue
        if not (-0.25 <= p_base[0] <= 0.25 and -0.36 <= p_base[1] <= -0.08):
            continue
        p_base[2] = float(np.clip(p_base[2], desk_z_min, desk_z_max))
        if cal.plate_base_m is not None:
            if float(np.linalg.norm(p_base[:2] - cal.plate_base_m[:2])) < tray_radius_m:
                continue
        cands.append(p_base)
    if not cands:
        return None
    if prev_pos_m is not None:
        # Maintain lock on the currently tracked rolling object
        cands.sort(key=lambda p: float(np.linalg.norm(p[:2] - prev_pos_m[:2])))
    else:
        cands.sort(key=lambda p: float(np.linalg.norm(p[:2])))
    return cands[0]


def _read_wrist_frame(cap_wrist: cv2.VideoCapture | None) -> np.ndarray | None:
    if cap_wrist is None or not cap_wrist.isOpened():
        return None
    for _ in range(3):
        cap_wrist.grab()
    ok, frame = cap_wrist.read()
    if not ok or frame is None:
        return None
    return cv2.rotate(frame, cv2.ROTATE_180)


def main() -> int:
    ap = argparse.ArgumentParser(description="Closed-loop Kalman dynamic chase & dual-verified grasp")
    ap.add_argument("--calib", required=True, help="Path to hand_eye_zed_so101.json")
    ap.add_argument("--front", default="/dev/v4l/by-id/usb-Technologies__Inc._ZED-M-video-index0")
    ap.add_argument("--wrist", default="/dev/v4l/by-id/usb-3.0_USB_Camera_3.0_USB_Camera-video-index0")
    ap.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5D16071021-if00")
    ap.add_argument("--robot-id", default="so101_follower")
    ap.add_argument("--no-wrist", action="store_true", help="Disable wrist camera in grasp verification")
    ap.add_argument("--cube", action="store_true", help="Color-agnostic saturation mode + wrist yaw alignment")
    ap.add_argument("--lead-time", type=float, default=0.18, help="Kalman intercept lookahead latency (s)")
    ap.add_argument("--pregrasp-dz", type=float, default=0.095, help="Tracking hover height above object (m)")
    ap.add_argument("--grasp-dz", type=float, default=-0.010, help="Grasp depth offset relative to object center (m)")
    ap.add_argument("--lift-dz", type=float, default=0.11, help="Lift height after verified grasp (m)")
    ap.add_argument("--desk-z-min", type=float, default=0.038, help="Min desk object Z (m)")
    ap.add_argument("--desk-z-max", type=float, default=0.056, help="Max desk object Z (m)")
    ap.add_argument("--tray-radius-m", type=float, default=0.085, help="Skip radius around A4 tray (m)")
    ap.add_argument("--align-tol-m", type=float, default=0.020, help="XY alignment tolerance to trigger descent (m)")
    ap.add_argument("--abort-roll-m", type=float, default=0.035, help="Abort descent if ball rolls further than this (m)")
    ap.add_argument("--max-grasp-speed", type=float, default=0.18, help="Max target speed (m/s) to initiate descent")
    ap.add_argument("--open-grip", type=float, default=80.0)
    ap.add_argument("--close-grip", type=float, default=2.0)
    ap.add_argument("--max-vel", type=float, default=65.0, help="Max joint speed (units/s)")
    ap.add_argument("--max-retries", type=int, default=6, help="Max chase/re-grasp attempts per object")
    ap.add_argument("--dry-s", type=float, default=15.0, help="Duration to stream Kalman tracker in dry-run (s)")
    ap.add_argument("--live", action="store_true", help="Actually actuate motors (default: dry-run)")
    args = ap.parse_args()

    cal = HandEyeCalibration.load(Path(args.calib))
    kin = SO101Kinematics(use_world_root=False)
    stereo_cfg = ZedStereoConfig(rotate_deg=180)
    det_cfg = (
        DetectorConfig(edge_mode="chroma", hsv_h_min=0, hsv_h_max=179, hsv_s_min=95, hsv_v_min=55, min_area_px=220.0, min_circularity=0.35)
        if args.cube
        else DetectorConfig(edge_mode="chroma")
    )
    tracker = KalmanTracker3D()
    verifier = DualGraspVerifier(empty_jaw_max=max(args.close_grip + 5.5, 8.5))

    print(f"[init] Loaded calib {args.calib} (RMSE={cal.rmse_m*1000:.2f}mm)")

    cap_front = cv2.VideoCapture(args.front, cv2.CAP_V4L2)
    cap_front.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap_front.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
    cap_front.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap_front.set(cv2.CAP_PROP_FPS, 30)
    if not cap_front.isOpened():
        print(f"ERROR: Could not open ZED-M {args.front}")
        return 1
    for _ in range(6):
        cap_front.read()

    cap_wrist = None
    if not args.no_wrist:
        cap_wrist = cv2.VideoCapture(args.wrist, cv2.CAP_V4L2)
        cap_wrist.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap_wrist.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap_wrist.set(cv2.CAP_PROP_FPS, 60)
        if not cap_wrist.isOpened():
            print("[WARN] 손목 카메라 열기 실패 -> 그리퍼 엔코더 단독 판정으로 전환합니다.")
            cap_wrist = None

    # Measure A4 tray anchor once at startup while arm is clear
    tray_comp = None
    if cal.tray_corners_cam_m is not None:
        trays = []
        for _ in range(6):
            ok, f = cap_front.read()
            if ok and f is not None:
                tc = detect_tray_corners_3d(f, stereo_cfg=stereo_cfg)
                if tc is not None:
                    trays.append(tc)
        if len(trays) >= 3:
            tc_fit = fit_rigid_transform(np.median(np.asarray(trays), axis=0), cal.tray_corners_cam_m)
            if tc_fit.rmse_m < 0.018:
                tray_comp = tc_fit
                deg = float(np.rad2deg(np.arccos(np.clip((np.trace(tc_fit.R) - 1.0) / 2.0, -1.0, 1.0))))
                print(f"[TrayAnchor] 실시간 카메라 보정 고정 (회전 Δ={deg:.1f}°, rmse={tc_fit.rmse_m*1000:.1f}mm)")

    robot = _connect_follower(args.port, args.robot_id, live=args.live)

    try:
        # DRY-RUN: stream real-time 3D Kalman position, velocity & intercept prediction
        if not args.live:
            print(f"\n[DRY-RUN] {args.dry_s:.0f}초간 실시간 3D 칼만 필터 추적 중 (공을 굴려보세요! Ctrl-C 종료)...")
            t_end = time.monotonic() + args.dry_s
            last_print = 0.0
            while time.monotonic() < t_end:
                now = time.monotonic()
                ok, frame = cap_front.read()
                if not ok or frame is None:
                    continue
                prev_p = tracker.x[:3] if tracker.initialized else None
                meas = _detect_target_in_base(
                    frame, stereo_cfg, det_cfg, cal, tray_comp,
                    args.desk_z_min, args.desk_z_max, args.tray_radius_m, prev_p,
                )
                if meas is not None:
                    tracker.update(meas, now)
                st = tracker.get_state(now, lead_time_s=args.lead_time)
                if st is not None and (now - last_print) >= 0.25:
                    last_print = now
                    print(
                        f"  [KF] pos=({st.pos_m[0]*100:+5.1f},{st.pos_m[1]*100:+5.1f})cm "
                        f"| vel=({st.vel_m_s[0]*100:+5.1f},{st.vel_m_s[1]*100:+5.1f})cm/s "
                        f"(|v|={st.speed_m_s*100:4.1f}cm/s) "
                        f"| pred=({st.pred_pos_m[0]*100:+5.1f},{st.pred_pos_m[1]*100:+5.1f})cm "
                        f"| age={st.age_s*1000:.0f}ms"
                    )
            print("[DRY-RUN] 완료! 실제 구동하려면 --live 옵션을 추가하세요.")
            return 0

        confirm = input(f"\n⚠️  LIVE 동적 추격 파지 (최대 {args.max_retries}회 재추격): 12V 스위치 준비됐나요? 'yes' 입력: ").strip()
        if confirm != "yes":
            print("취소되었습니다.")
            return 0

        # Lift to safe high transit pose first
        print("[LIVE] 상공 안전 대기 자세로 상승...")
        _move_smooth(robot, HIGH_TRANSIT_POSE, max_vel=args.max_vel)

        for retry in range(1, args.max_retries + 1):
            print(f"\n================ [추격 시도 {retry}/{args.max_retries}] TRACK 시작 ================")
            tracker.reset()
            aligned_since: float | None = None
            last_t = time.monotonic()
            last_log = 0.0
            grasped_ok = False
            grasp_target: np.ndarray | None = None

            # --- STATE: TRACK (30 Hz closed-loop hover chase) ---
            track_deadline = time.monotonic() + 18.0
            while time.monotonic() < track_deadline:
                now = time.monotonic()
                dt = max(now - last_t, 1e-3)
                last_t = now

                ok, frame = cap_front.read()
                if not ok or frame is None:
                    continue
                prev_p = tracker.x[:3] if tracker.initialized else None
                meas = _detect_target_in_base(
                    frame, stereo_cfg, det_cfg, cal, tray_comp,
                    args.desk_z_min, args.desk_z_max, args.tray_radius_m, prev_p,
                )
                if meas is not None:
                    tracker.update(meas, now)
                st = tracker.get_state(now, lead_time_s=args.lead_time)
                if st is None or st.age_s > 0.6:
                    aligned_since = None
                    continue

                hover_pos = st.pred_pos_m + np.array([0.0, 0.0, args.pregrasp_dz])
                cur6 = _read_joints6(robot)
                ee_pos, _ = kin.fk(cur6[:5])
                xy_err = float(np.linalg.norm(ee_pos[:2] - st.pred_pos_m[:2]))

                ik_hover = kin.ik_topdown(hover_pos, q_init_units=cur6[:5], align_yaw=args.cube)
                if ik_hover.pos_err_m < 0.030:
                    target6 = np.append(ik_hover.units, args.open_grip)
                    _step_toward(robot, cur6, target6, max_step=args.max_vel * dt)

                if (now - last_log) >= 0.35:
                    last_log = now
                    print(
                        f"  [TRACK] xy_err={xy_err*100:4.1f}cm | |v|={st.speed_m_s*100:4.1f}cm/s "
                        f"| pred=({st.pred_pos_m[0]*100:+5.1f},{st.pred_pos_m[1]*100:+5.1f})cm"
                    )

                if st.updates >= 3 and xy_err <= args.align_tol_m and st.speed_m_s <= args.max_grasp_speed:
                    if aligned_since is None:
                        aligned_since = now
                    elif (now - aligned_since) >= 0.12:
                        grasp_target = st.pred_pos_m.copy()
                        print(f"[DESCEND] 정렬 완료 (오차 {xy_err*100:.1f}cm, 속도 {st.speed_m_s*100:.1f}cm/s) -> 하강 파지!")
                        break
                else:
                    aligned_since = None

            if grasp_target is None:
                print("[WARN] 추적 시간 초과 — 물체가 작업 반경에 없거나 계속 빠르게 이동 중입니다.")
                break

            # --- STATE: DESCEND (with mid-descent roll-away abort!) ---
            grasp_pos = grasp_target + np.array([0.0, 0.0, args.grasp_dz])
            ik_grasp = kin.ik_topdown(grasp_pos, q_init_units=_read_joints6(robot)[:5], align_yaw=args.cube)
            if ik_grasp.pos_err_m > 0.015:
                print(f"[WARN] Grasp IK 수렴 실패 ({ik_grasp.pos_err_m*1000:.1f}mm) -> 재추격!")
                continue

            aborted = False
            cur = _read_joints6(robot)
            goal_open = np.append(ik_grasp.units, args.open_grip)
            descend_steps = max(int(np.ceil(float(np.max(np.abs(goal_open - cur))) / (args.max_vel * 0.7) * 25.0)), 4)
            for s in range(1, descend_steps + 1):
                _send_joints6(robot, cur + (s / descend_steps) * (goal_open - cur))
                # Mid-descent check: did the orange roll away before contact?
                if s <= descend_steps // 2 and s % 3 == 0:
                    ok_d, frame_d = cap_front.read()
                    if ok_d and frame_d is not None:
                        m_d = _detect_target_in_base(
                            frame_d, stereo_cfg, det_cfg, cal, tray_comp,
                            args.desk_z_min, args.desk_z_max, args.tray_radius_m, grasp_target,
                        )
                        if m_d is not None and float(np.linalg.norm(m_d[:2] - grasp_target[:2])) > args.abort_roll_m:
                            print("[ABORT] 하강 중 물체가 굴러 도망감 -> 즉시 상승 후 재추격!")
                            aborted = True
                            break
                time.sleep(0.035)

            if aborted:
                ik_up = kin.ik_topdown(grasp_target + np.array([0.0, 0.0, args.pregrasp_dz]), q_init_units=_read_joints6(robot)[:5], align_yaw=args.cube)
                _move_smooth(robot, np.append(ik_up.units, args.open_grip), max_vel=args.max_vel)
                continue

            # --- STATE: GRASP & DUAL VERIFICATION ---
            _move_smooth(robot, np.append(ik_grasp.units, args.close_grip), max_vel=args.max_vel)
            time.sleep(0.25)

            # Small verification lift (+5 cm)
            verify_pos = grasp_target + np.array([0.0, 0.0, 0.055])
            ik_verify = kin.ik_topdown(verify_pos, q_init_units=_read_joints6(robot)[:5], align_yaw=args.cube)
            if ik_verify.pos_err_m < 0.025:
                _move_smooth(robot, np.append(ik_verify.units, args.close_grip), max_vel=args.max_vel * 0.8)
            time.sleep(0.20)

            grip_now = float(_read_joints6(robot)[5])
            wrist_img = _read_wrist_frame(cap_wrist)
            check = verifier.verify(grip_now, wrist_img)
            print(f"[VERIFY] grasped={check.grasped} (conf={check.confidence:.2f}) | {check.reason}")

            if not check.grasped:
                print("[RETRY] 놓침/미끄러짐 감지! 그릇 헛걸음 없이 즉시 그리퍼 열고 재추격합니다!")
                _move_smooth(robot, np.append(_read_joints6(robot)[:5], args.open_grip), max_vel=args.max_vel)
                continue

            # --- STATE: PLACE IN A4 TRAY ---
            grasped_ok = True
            ik_lift = kin.ik_topdown(grasp_target + np.array([0.0, 0.0, args.lift_dz]), q_init_units=_read_joints6(robot)[:5], align_yaw=args.cube)
            if ik_lift.pos_err_m < 0.030:
                _move_smooth(robot, np.append(ik_lift.units, args.close_grip), max_vel=args.max_vel)

            if cal.plate_base_m is not None:
                p_hi = cal.plate_base_m + np.array([0.0, 0.0, args.lift_dz])
                p_lo = cal.plate_base_m + np.array([0.0, 0.0, 0.025])
                ik_phi = kin.ik_topdown(p_hi, q_init_units=_read_joints6(robot)[:5])
                ik_plo = kin.ik_topdown(p_lo, q_init_units=ik_phi.units)
                if ik_phi.pos_err_m < 0.035 and ik_plo.pos_err_m < 0.035:
                    print("[PLACE] A4 그릇 위로 이동 -> 내려놓기...")
                    _move_smooth(robot, np.append(ik_phi.units, args.close_grip), max_vel=args.max_vel)
                    _move_smooth(robot, np.append(ik_plo.units, args.close_grip), max_vel=args.max_vel * 0.7)
                    _move_smooth(robot, np.append(ik_plo.units, args.open_grip), max_vel=args.max_vel)
                    time.sleep(0.25)
                    _move_smooth(robot, np.append(ik_phi.units, args.open_grip), max_vel=args.max_vel)
            break

        print("[LIVE] 초기 대기 자세로 복귀...")
        _move_smooth(robot, REST_POSE, max_vel=args.max_vel)
        print("[DONE] 성공적으로 수거 완료!" if grasped_ok else "[DONE] 최대 재시도 도달 후 안전 종료.")
        return 0
    finally:
        cap_front.release()
        if cap_wrist is not None:
            cap_wrist.release()
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
