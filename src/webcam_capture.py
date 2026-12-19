"""Real 21-Keypoint Hand Tracker using MediaPipe 1.5 HandLandmarker (Zero-Lag Threaded Stream).

Key fixes for smooth live Android/IP-Webcam streaming:
  - Dedicated background grabber thread drops stale MJPEG frames -> zero buffer lag!
  - Crisp, non-overlapping AR target zones with dark-backed high-contrast labels mapped 1-to-1
    to the exact MuJoCo bench objects.
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from .compiler import default_sme_scene
from .schema import DemoTrajectory, HandWaypoint, WorkspaceScene

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

# Clean, well-separated screen coordinates (u, v) for the AR bench zones (zero overlap!)
AR_ZONE_SCREEN_POS: dict[str, tuple[float, float, str]] = {
    "vial_blue": (0.14, 0.72, "BLUE VIAL"),
    "part_steel": (0.28, 0.56, "STEEL PART"),
    "fixture_pillar": (0.50, 0.64, "RED OBSTACLE"),
    "tray_qc": (0.72, 0.56, "YELLOW QC"),
    "tray_ok": (0.86, 0.72, "GREEN OK"),
    "human_loading_zone": (0.86, 0.28, "HUMAN ZONE"),
}


class _LatestFrameReader:
    """Background thread that constantly drains the camera buffer so live IP streams never lag."""

    def __init__(self, source: int | str) -> None:
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Camera source '{source}' not accessible.")
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.005)

    def read_latest(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def close(self) -> None:
        self._stopped = True
        self._thread.join(timeout=0.5)
        self.cap.release()


def _create_hand_landmarker(running_mode: mp_vision.RunningMode) -> mp_vision.HandLandmarker:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"MediaPipe model missing at {MODEL_PATH}")
    base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=running_mode,
        num_hands=1,
        min_hand_detection_confidence=0.45,
        min_hand_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


def _cam_uv_to_robot_xyz(u: float, v: float, scene: WorkspaceScene) -> tuple[float, float, float]:
    """Map screen (u, v) cleanly onto the MuJoCo bench so pointing inside an AR zone hits it accurately."""
    # Check proximity to any displayed AR zone for crisp alignment, while preserving smooth Z height
    obj_by_id = {o.id: o for o in scene.objects}
    best_id, best_d = None, 999.0
    for oid, (zu, zv, _) in AR_ZONE_SCREEN_POS.items():
        if oid in obj_by_id:
            d = math.hypot(u - zu, v - zv)
            if d < best_d:
                best_d = d
                best_id = oid

    if best_id is not None and best_d < 0.085:
        o = obj_by_id[best_id]
        rx, ry = o.x, o.y
    else:
        # Smooth continuous mapping across tabletop (preserves ambiguous midpoints & out-of-zone moves!)
        ry = round((u - 0.50) * 0.72, 3)
        rx = round(0.42 - (v - 0.64) * 0.35, 3)

    # Vertical height Z: top of frame (v=0.20) -> high safe lift (0.36m); bottom (v=0.78) -> bench (0.05m)
    rz = round(max(0.05, min(0.38, (0.82 - v) * 0.58)), 3)
    return rx, ry, rz


def _draw_ar_bench_overlay(frame: np.ndarray, scene: WorkspaceScene) -> None:
    """Draw crisp, non-overlapping, high-contrast AR zones onto the camera view."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Safe-lift horizontal guide line above center obstacle (v=0.34 -> z ~ 0.28m)
    safe_y = int(0.34 * h)
    cv2.line(frame, (int(0.38 * w), safe_y), (int(0.62 * w), safe_y), (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "SAFE LIFT LINE", (int(0.41 * w), safe_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

    for o in scene.objects:
        if o.id not in AR_ZONE_SCREEN_POS:
            continue
        u, v, short_lbl = AR_ZONE_SCREEN_POS[o.id]
        px, py = int(u * w), int(v * h)
        r, g, b = o.color_rgb
        bgr = (int(b * 255), int(g * 255), int(r * 255))

        if o.role == "tray":
            bw, bh = 38, 24
            cv2.rectangle(overlay, (px - bw, py - bh), (px + bw, py + bh), bgr, -1)
            cv2.rectangle(frame, (px - bw, py - bh), (px + bw, py + bh), (255, 255, 255), 2)
            cv2.rectangle(frame, (px - bw + 2, py - bh + 2), (px + bw - 2, py + bh - 2), bgr, 2)
            lbl_y = py + bh + 16
        elif o.role == "obstacle":
            bw, bh = 26, 54
            cv2.rectangle(overlay, (px - bw, py - bh), (px + bw, py + bh), bgr, -1)
            cv2.rectangle(frame, (px - bw, py - bh), (px + bw, py + bh), (255, 255, 255), 2)
            lbl_y = py + bh + 16
        else:
            rad = 26
            cv2.circle(overlay, (px, py), rad, bgr, -1)
            cv2.circle(frame, (px, py), rad, (255, 255, 255), 2)
            cv2.circle(frame, (px, py), rad - 2, bgr, 2)
            lbl_y = py + rad + 16

        # Dark pill background behind text so labels are always 100% readable
        (tw, th), _ = cv2.getTextSize(short_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        tx = max(4, min(w - tw - 6, px - tw // 2))
        ty = min(h - 6, lbl_y)
        cv2.rectangle(frame, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 3), (15, 18, 24), -1)
        cv2.putText(frame, short_lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.48, frame, 0.52, 0, frame)


def _draw_hand_skeleton(frame: np.ndarray, landmarks: list, pinch_closed: bool) -> tuple[float, float, int, int]:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (240, 245, 250), 2, cv2.LINE_AA)
    for i, (px, py) in enumerate(pts):
        col = (0, 140, 255) if (i in (4, 8) and pinch_closed) else (60, 235, 120)
        cv2.circle(frame, (px, py), 6 if i in (4, 8) else 3, col, -1)

    thumb, index = landmarks[4], landmarks[8]
    u_norm = 0.5 * (thumb.x + index.x)
    v_norm = 0.5 * (thumb.y + index.y)
    return u_norm, v_norm, int(u_norm * w), int(v_norm * h)


def _detect_pinch(landmarks: list) -> bool:
    thumb, index = landmarks[4], landmarks[8]
    wrist, mid_mcp = landmarks[0], landmarks[9]
    palm_scale = max(0.04, math.hypot(wrist.x - mid_mcp.x, wrist.y - mid_mcp.y))
    tip_dist = math.hypot(thumb.x - index.x, thumb.y - index.y)
    return (tip_dist / palm_scale) < 0.42


def process_video_file_demo(
    video_path: str | Path,
    instruction: str = "",
    scene: WorkspaceScene | None = None,
    annotated_out_path: Path | None = None,
    mirror: bool = False,
) -> tuple[DemoTrajectory, str | None]:
    """Process a phone-recorded MP4/MOV video with MediaPipe 1.5 HandLandmarker."""
    scene = scene or default_sme_scene()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 5 or fps > 120:
        fps = 30.0

    landmarker = _create_hand_landmarker(mp_vision.RunningMode.VIDEO)
    waypoints: list[HandWaypoint] = []
    trail_px: list[tuple[int, int, bool]] = []
    frames_rgb: list[np.ndarray] = []

    frame_idx = 0
    stride = 2 if fps > 40 else 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % stride != 0:
            continue

        if mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        if w > 640:
            scale = 640.0 / w
            frame = cv2.resize(frame, (640, int(h * scale)))
            h, w = frame.shape[:2]

        ts_ms = int((frame_idx / fps) * 1000.0)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = landmarker.detect_for_video(mp_img, ts_ms)

        _draw_ar_bench_overlay(frame, scene)

        pinch_closed = False
        if res.hand_landmarks:
            lms = res.hand_landmarks[0]
            pinch_closed = _detect_pinch(lms)
            u_norm, v_norm, cx, cy = _draw_hand_skeleton(frame, lms, pinch_closed)
            trail_px.append((cx, cy, pinch_closed))
            rx, ry, rz = _cam_uv_to_robot_xyz(u_norm, v_norm, scene)
            waypoints.append(HandWaypoint(t=round(ts_ms / 1000.0, 2), x=rx, y=ry, z=rz, pinch_closed=pinch_closed))

        for i in range(1, len(trail_px)):
            p0, p1 = trail_px[i - 1], trail_px[i]
            col = (0, 140, 255) if p1[2] else (60, 235, 120)
            cv2.line(frame, (p0[0], p0[1]), (p1[0], p1[1]), col, 3)

        cv2.rectangle(frame, (0, 0), (w, 40), (15, 18, 24), -1)
        state = "GRASP (PINCH)" if pinch_closed else ("HAND OK" if res.hand_landmarks else "NO HAND")
        cv2.putText(frame, f"MediaPipe 21-pt | {state} | pts={len(waypoints)}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 235, 120), 2)

        if annotated_out_path is not None:
            frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
    landmarker.close()

    out_str = None
    if annotated_out_path is not None and frames_rgb:
        annotated_out_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(annotated_out_path, frames_rgb, fps=max(12, int(fps / stride)))
        out_str = str(annotated_out_path)

    if len(waypoints) < 4:
        raise RuntimeError("Hand not detected in enough frames (<4). Ensure good lighting and keep hand visible.")

    demo = DemoTrajectory(
        demo_id="phone_video",
        title=f"Phone Video Demo ({Path(video_path).name})",
        waypoints=waypoints,
        instruction=instruction,
        source="webcam",
    )
    return demo, out_str


def record_webcam_demo(
    duration_s: float | None = None,
    instruction: str = "",
    camera_source: int | str = 0,
    scene: WorkspaceScene | None = None,
    flip_horizontal: bool = True,
    rotate_180: bool = False,
    annotated_out_path: Path | None = None,
) -> tuple[DemoTrajectory, str | None]:
    """Two-phase zero-lag live capture:
    1) Record smooth live stream with lightweight AR overlay (NO MediaPipe during preview -> zero lag!)
    2) After SPACE / q, run MediaPipe 21-pt HandLandmarker offline on the captured clip (~2s).
    """
    scene = scene or default_sme_scene()
    reader = _LatestFrameReader(camera_source)

    raw_frames_bgr: list[tuple[float, np.ndarray]] = []
    t0 = time.time()
    max_s = duration_s if duration_s is not None else 300.0

    win_name = "Apprendista — Live Record (SPACE / q to finish)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1120, 720)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)

    try:
        last_saved_t = -1.0
        while True:
            frame = reader.read_latest()
            if frame is None:
                time.sleep(0.005)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord(" "), 27):
                    break
                continue

            if rotate_180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            if flip_horizontal:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            if w > 640:
                scale = 640.0 / w
                frame = cv2.resize(frame, (640, int(h * scale)))
                h, w = frame.shape[:2]

            elapsed = time.time() - t0
            # Sample ~15 FPS of raw clean frames (plenty for smooth hand tracking, zero RAM bloat)
            if elapsed - last_saved_t >= 0.065 and len(raw_frames_bgr) < 900:
                raw_frames_bgr.append((elapsed, frame.copy()))
                last_saved_t = elapsed

            # Lightweight AR overlay only — ZERO ML inference during live recording!
            _draw_ar_bench_overlay(frame, scene)
            cv2.rectangle(frame, (0, 0), (w, 56), (15, 18, 24), -1)
            cv2.putText(
                frame,
                f"LIVE REC {elapsed:.1f}s (ZERO-LAG) | frames={len(raw_frames_bgr)} | [SPACE / q] STOP & ANALYZE",
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (80, 235, 120),
                2,
            )
            cv2.putText(
                frame,
                "Pinch on BLUE VIAL / STEEL -> lift above SAFE LIFT LINE -> open on GREEN/YELLOW",
                (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (225, 230, 235),
                1,
            )
            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord(" "), 27) or elapsed >= max_s:
                break
    finally:
        reader.close()
        cv2.destroyAllWindows()

    if len(raw_frames_bgr) < 4:
        raise RuntimeError("Recording too short (<4 frames). Record at least 1–2 seconds before stopping.")

    # --- Phase 2: Fast offline MediaPipe 21-pt HandLandmarker pass ---
    landmarker = _create_hand_landmarker(mp_vision.RunningMode.VIDEO)
    waypoints: list[HandWaypoint] = []
    trail_px: list[tuple[int, int, bool]] = []
    frames_rgb: list[np.ndarray] = []
    last_ts_ms = -1

    try:
        for t_sec, raw_bgr in raw_frames_bgr:
            ts_ms = max(last_ts_ms + 1, int(t_sec * 1000.0))
            last_ts_ms = ts_ms
            rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, ts_ms)

            vis = raw_bgr.copy()
            _draw_ar_bench_overlay(vis, scene)

            pinch_closed = False
            if res.hand_landmarks:
                lms = res.hand_landmarks[0]
                pinch_closed = _detect_pinch(lms)
                u_norm, v_norm, cx, cy = _draw_hand_skeleton(vis, lms, pinch_closed)
                trail_px.append((cx, cy, pinch_closed))
                rx, ry, rz = _cam_uv_to_robot_xyz(u_norm, v_norm, scene)
                waypoints.append(HandWaypoint(t=round(t_sec, 2), x=rx, y=ry, z=rz, pinch_closed=pinch_closed))

            for i in range(1, len(trail_px)):
                p0, p1 = trail_px[i - 1], trail_px[i]
                col = (0, 140, 255) if p1[2] else (60, 235, 120)
                cv2.line(vis, (p0[0], p0[1]), (p1[0], p1[1]), col, 3)

            h, w = vis.shape[:2]
            cv2.rectangle(vis, (0, 0), (w, 40), (15, 18, 24), -1)
            state = "GRASP (PINCH)" if pinch_closed else ("HAND OK" if res.hand_landmarks else "NO HAND")
            cv2.putText(vis, f"MediaPipe 21-pt | t={t_sec:.1f}s | {state} | pts={len(waypoints)}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 235, 120), 2)

            if annotated_out_path is not None:
                frames_rgb.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    finally:
        landmarker.close()

    out_str = None
    if annotated_out_path is not None and frames_rgb:
        annotated_out_path.parent.mkdir(parents=True, exist_ok=True)
        total_dur = max(0.5, raw_frames_bgr[-1][0])
        est_fps = max(10, min(25, int(len(frames_rgb) / total_dur)))
        imageio.mimsave(annotated_out_path, frames_rgb, fps=est_fps)
        out_str = str(annotated_out_path)

    if len(waypoints) < 4:
        raise RuntimeError("Hand not detected in enough frames (<4). Ensure good lighting and keep hand visible.")

    demo = DemoTrajectory(
        demo_id="live_webcam",
        title=f"Live Camera Demo ({raw_frames_bgr[-1][0]:.1f}s)",
        waypoints=waypoints,
        instruction=instruction,
        source="webcam",
    )
    return demo, out_str
