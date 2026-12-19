"""Prompt-Guided Real Object Detection & Movement Tracking (YOLO11 on RTX 4070 + LLM/Offline Parser).

Workflow:
  1. Parse natural-language prompt (Italian or English; uses OpenAI/LM-Studio LLM if configured in .env,
     otherwise fast deterministic bilingual parser -> 100% offline safe).
  2. Run YOLO11 (`models/yolo11n.pt`) on GPU/CPU over the live camera/tablet stream (or uploaded video).
  3. Automatically detect the real tabletop objects (pick target, destination, obstacles) and track
     the physical displacement of the target object as the operator moves it!
  4. Synthesize a dynamic 3D WorkspaceScene + DemoTrajectory ready for Ask-Back, KUKA KRL compilation,
     and real KUKA LBR iisy 3 R760 MuJoCo verification.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from .schema import DemoTrajectory, HandWaypoint, WorkspaceObject, WorkspaceScene
from .webcam_capture import (
    _LatestFrameReader,
    _create_hand_landmarker,
    _detect_pinch,
    _draw_hand_skeleton,
)

YOLO_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yolo11n.pt"
# Ensure Ultralytics stores config inside repo outputs (avoids permission warnings on Windows)
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent.parent / "outputs" / ".ultralytics"))

# Bilingual Italian/English synonyms -> YOLO COCO class names
OBJECT_SYNONYMS: dict[str, str] = {
    "bottle": "bottle",
    "bottiglia": "bottle",
    "bottiglietta": "bottle",
    "fiala": "bottle",
    "fialetta": "bottle",
    "vial": "bottle",
    "cup": "cup",
    "tazza": "cup",
    "bicchiere": "cup",
    "mug": "cup",
    "phone": "cell phone",
    "cell phone": "cell phone",
    "smartphone": "cell phone",
    "telefono": "cell phone",
    "cellulare": "cell phone",
    "mouse": "mouse",
    "book": "book",
    "libro": "book",
    "scatola": "book",
    "box": "book",
    "tray": "book",
    "vassoio": "book",
    "bowl": "bowl",
    "ciotola": "bowl",
    "scissors": "scissors",
    "forbici": "scissors",
    "remote": "remote",
    "telecomando": "remote",
    "highlighter": "highlighter",
    "higlighter": "highlighter",
    "evidenziatore": "highlighter",
    "marker": "highlighter",
    "pen": "highlighter",
    "penna": "highlighter",
    "apple": "apple",
    "mela": "apple",
    "banana": "banana",
    "orange": "orange",
    "arancia": "orange",
    "keyboard": "keyboard",
    "tastiera": "keyboard",
    "backpack": "backpack",
    "zaino": "backpack",
    "fork": "fork",
    "knife": "knife",
    "spoon": "spoon",
    "toothbrush": "toothbrush",
}

ROLE_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "pickable": (0.15, 0.48, 0.94),
    "tray": (0.18, 0.74, 0.36),
    "obstacle": (0.88, 0.22, 0.22),
    "human_zone": (0.95, 0.52, 0.10),
}


@dataclass
class PromptIntent:
    raw_prompt: str
    pick_class: str
    pick_color: str | None = None   # e.g. 'yellow', 'green', 'pink', 'orange', 'blue', 'red'
    place_class: str | None = None
    place_color: str | None = None
    avoid_classes: list[str] = field(default_factory=list)
    fragile: bool = False
    parser_source: str = "offline_nlp"


COLOR_RGB_MAP: dict[str, tuple[float, float, float]] = {
    "red": (0.82, 0.16, 0.16),
    "blue": (0.16, 0.44, 0.90),
    "green": (0.20, 0.84, 0.28),
    "yellow": (0.96, 0.88, 0.12),
    "pink": (0.95, 0.24, 0.62),
    "orange": (0.98, 0.50, 0.08),
}


def _extract_color_hint(text: str) -> str | None:
    t = text.lower()
    if any(w in t for w in ("yellow", "giallo", "gialla")):
        return "yellow"
    if any(w in t for w in ("pink", "rosa", "magenta", "fucsia")):
        return "pink"
    if any(w in t for w in ("orange", "arancio", "arancione")):
        return "orange"
    if any(w in t for w in ("green", "verde")):
        return "green"
    if any(w in t for w in ("blue", "blu", "azzurr")):
        return "blue"
    if any(w in t for w in ("red", "rosso", "rossa")):
        return "red"
    return None


def _detect_color_blob(
    frame_bgr: np.ndarray,
    color_name: str,
    min_ratio: float = 0.012,
    max_ratio: float = 0.40,
    exclude_uv: tuple[float, float] | None = None,
) -> tuple[float, float, float, tuple[int, int, int, int]] | None:
    """OpenCV HSV color-guided detector for colored targets (e.g. 'red book', 'yellow highlighter')."""
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    if color_name == "red":
        m1 = cv2.inRange(hsv, np.array([0, 95, 60]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([168, 95, 60]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
    elif color_name == "orange":
        mask = cv2.inRange(hsv, np.array([10, 120, 90]), np.array([22, 255, 255]))
    elif color_name == "yellow":
        mask = cv2.inRange(hsv, np.array([20, 95, 95]), np.array([38, 255, 255]))
    elif color_name == "green":
        mask = cv2.inRange(hsv, np.array([38, 80, 65]), np.array([86, 255, 255]))
    elif color_name == "blue":
        mask = cv2.inRange(hsv, np.array([96, 90, 55]), np.array([134, 255, 255]))
    elif color_name == "pink":
        mask = cv2.inRange(hsv, np.array([140, 80, 80]), np.array([170, 255, 255]))
    else:
        return None

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best = None
    best_area = 0.0
    frame_area = float(w * h)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        ratio = area / frame_area
        if min_ratio <= ratio <= max_ratio and area > best_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            u = (x + bw * 0.5) / float(w)
            v = (y + bh * 0.5) / float(h)
            if exclude_uv is not None and math.hypot(u - exclude_uv[0], v - exclude_uv[1]) < 0.08:
                continue
            best_area = area
            best = (u, v, bh / float(h), (x, y, x + bw, y + bh))
    return best


def _detect_any_highlighter(
    frame_bgr: np.ndarray,
    preferred_color: str | None = None,
    avoid_color: str | None = None,
) -> tuple[float, float, float, tuple[int, int, int, int], str] | None:
    """Detect a fluorescent/colored highlighter (smaller min_ratio than a book!)."""
    search_order = [preferred_color] if preferred_color else ["yellow", "green", "pink", "orange", "blue"]
    for col in search_order:
        if not col or (preferred_color is None and col == avoid_color):
            continue
        blob = _detect_color_blob(frame_bgr, col, min_ratio=0.0025, max_ratio=0.14)
        if blob is not None:
            return (*blob, col)
    return None


def parse_prompt_for_objects(prompt: str) -> PromptIntent:
    """Extract (pick_class, place_class, avoid_classes) from text/spoken prompt.

    Uses OpenAI-compatible LLM if OPENAI_API_KEY / VLM_BASE_URL is configured; otherwise instant offline parser.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("VLM_BASE_URL", "").strip()
    if api_key or base_url:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key or "lm-studio", base_url=base_url or None)
            model = os.getenv("VLM_MODEL", "gpt-4o-mini")
            valid_classes = sorted(set(OBJECT_SYNONYMS.values()))
            sys_msg = (
                "Extract robot manipulation objects from the user's instruction and map them ONLY to these "
                f"COCO classes: {valid_classes}. Return strict JSON: "
                '{"pick_class": "...", "place_class": "..." or null, "avoid_classes": [...], "fragile": bool}.'
            )
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150,
            )
            raw = resp.choices[0].message.content or "{}"
            data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            if data.get("pick_class") in valid_classes:
                t_low = prompt.lower()
                s_idx = len(t_low)
                for sep in (" and move", " move ", " on the ", " onto ", " to the ", " in the ", " su ", " sul ", " sulla ", " vicino "):
                    p = t_low.find(sep)
                    if p != -1 and p < s_idx:
                        s_idx = p
                return PromptIntent(
                    raw_prompt=prompt,
                    pick_class=data["pick_class"],
                    pick_color=_extract_color_hint(t_low[:s_idx]),
                    place_class=data.get("place_class") if data.get("place_class") in valid_classes else None,
                    place_color=_extract_color_hint(t_low[s_idx:]) if s_idx < len(t_low) else None,
                    avoid_classes=[c for c in data.get("avoid_classes", []) if c in valid_classes],
                    fragile=bool(data.get("fragile", False)),
                    parser_source=f"llm:{model}",
                )
        except Exception:
            pass

    # Deterministic bilingual (IT + EN) offline parser — zero latency, zero failure
    text = prompt.lower()
    found_mentions: list[tuple[int, str]] = []
    for word, coco in sorted(OBJECT_SYNONYMS.items(), key=lambda kv: -len(kv[0])):
        idx = text.find(word)
        if idx != -1:
            found_mentions.append((idx, coco))
    found_mentions.sort(key=lambda x: x[0])

    # Deduplicate preserving order of appearance in sentence
    ordered_classes: list[str] = []
    for _, cls_name in found_mentions:
        if cls_name not in ordered_classes:
            ordered_classes.append(cls_name)

    avoid_markers = ("avoid", "evita", "ostacol", "senza toccare", "around", "over", "sopra")
    avoid_pos = min((text.find(m) for m in avoid_markers if text.find(m) != -1), default=len(text) + 1)

    pick_class = ordered_classes[0] if ordered_classes else "bottle"
    place_class = None
    avoid_classes: list[str] = []

    for idx, cls_name in found_mentions:
        if cls_name == pick_class:
            continue
        if idx > avoid_pos:
            if cls_name not in avoid_classes:
                avoid_classes.append(cls_name)
        elif place_class is None:
            place_class = cls_name
        elif cls_name not in avoid_classes:
            avoid_classes.append(cls_name)

    # Split prompt around move/place verbs so pick_color and place_color don't collide!
    split_idx = len(text)
    for sep in (" and move", " move ", " on the ", " onto ", " to the ", " in the ", " su ", " sul ", " sulla ", " vicino "):
        p = text.find(sep)
        if p != -1 and p < split_idx:
            split_idx = p
    pick_color = _extract_color_hint(text[:split_idx])
    place_color = _extract_color_hint(text[split_idx:]) if split_idx < len(text) else None

    fragile = any(w in text for w in ("fragil", "vetro", "glass", "vial", "fial", "piano", "slow", "gentle"))
    return PromptIntent(
        raw_prompt=prompt,
        pick_class=pick_class,
        pick_color=pick_color,
        place_class=place_class,
        place_color=place_color,
        avoid_classes=avoid_classes,
        fragile=fragile,
        parser_source="offline_nlp",
    )


IGNORE_BG_CLASSES = {"person", "dining table", "chair", "couch", "bed", "tv", "refrigerator", "door", "window"}


def _uv_to_bench_xyz(u: float, v: float) -> tuple[float, float, float]:
    """Map normalized image coordinates (u, v) cleanly into KUKA LBR iisy 3 R760 tabletop space (meters)."""
    ry = round((u - 0.50) * 0.62, 3)
    # Spread depth X slightly across tabletop so objects at different table depths never overlap!
    rx = round(max(0.26, min(0.54, 0.28 + (1.0 - v) * 0.28)), 3)
    rz = round(max(0.05, min(0.36, (0.84 - v) * 0.56)), 3)
    return rx, ry, rz


def _cluster_detections(
    samples: list[tuple[str, float, float, float]], merge_radius: float = 0.12, min_frames: int = 6
) -> list[tuple[str, float, float, float, int]]:
    """Cluster repeated frame detections into stable physical object instances (eliminates flicker artifacts)."""
    clusters: list[dict] = []
    for cls_name, u, v, bh in samples:
        matched = None
        for cl in clusters:
            if cl["cls"] == cls_name and math.hypot(u - cl["u"], v - cl["v"]) < merge_radius:
                matched = cl
                break
        if matched is None:
            clusters.append({"cls": cls_name, "us": [u], "vs": [v], "bhs": [bh], "u": u, "v": v})
        else:
            matched["us"].append(u)
            matched["vs"].append(v)
            matched["bhs"].append(bh)
            matched["u"] = float(np.median(matched["us"]))
            matched["v"] = float(np.median(matched["vs"]))
    stable = [
        (cl["cls"], cl["u"], cl["v"], float(np.median(cl["bhs"])), len(cl["us"]))
        for cl in clusters
        if len(cl["us"]) >= min_frames
    ]
    stable.sort(key=lambda item: -item[4])
    return stable


def _load_yolo():
    from ultralytics import YOLO

    if not YOLO_MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLO11 weights missing at {YOLO_MODEL_PATH}")
    return YOLO(str(YOLO_MODEL_PATH))


def record_real_object_demo(
    prompt: str,
    camera_source: int | str = 0,
    flip_horizontal: bool = True,
    rotate_180: bool = False,
    annotated_out_path: Path | None = None,
) -> tuple[DemoTrajectory, WorkspaceScene, PromptIntent, str | None, list[str]]:
    """Live YOLO11 object tracking on RTX 4070:
      - Finds real objects named in the prompt on the table
      - Tracks the physical movement of the target object as the human moves it
      - Builds a dynamic 3D MuJoCo WorkspaceScene matching the detected real objects!
    """
    intent = parse_prompt_for_objects(prompt)
    model = _load_yolo()
    landmarker = _create_hand_landmarker(mp_vision.RunningMode.VIDEO)
    reader = _LatestFrameReader(camera_source)

    target_track: list[tuple[float, float, float, float, bool]] = []  # (t, u, v, box_h_norm, is_gripped)
    hand_track: list[tuple[float, float, float, bool]] = []          # (t, u, v, is_gripped)
    dest_samples: list[tuple[float, float]] = []
    all_scene_samples: list[tuple[str, float, float, float]] = []    # (cls_name, u, v, bh_norm)
    multi_target_frames = 0
    frames_rgb: list[np.ndarray] = []
    trail_px: list[tuple[int, int, bool]] = []
    t0 = time.time()
    last_ts_ms = -1
    frame_counter = 0

    # Anchor initial resting position + EMA smoother for rock-steady tracking (zero jitter!)
    anchor_samples: list[tuple[float, float]] = []
    anchor_uv: tuple[float, float] | None = None
    prev_obj_uv: tuple[float, float] | None = None
    smooth_uv: tuple[float, float] | None = None
    smooth_box: np.ndarray | None = None
    still_frames_after_move = 0
    ever_gripped = False

    win_name = "Apprendista Live - YOLO11 + Hand (SPACE or q to stop)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1120, 720)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)

    try:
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
            ts_ms = max(last_ts_ms + 1, int(elapsed * 1000.0))
            last_ts_ms = ts_ms
            frame_counter += 1

            # 1) MediaPipe 21-pt Hand Tracking (live skeleton + pinch)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            h_res = landmarker.detect_for_video(mp_img, ts_ms)
            hand_pinch = False
            hand_uv: tuple[float, float] | None = None
            hand_px: tuple[int, int] | None = None
            if h_res.hand_landmarks:
                lms = h_res.hand_landmarks[0]
                hand_pinch = _detect_pinch(lms)
                hu, hv, hcx, hcy = _draw_hand_skeleton(frame, lms, hand_pinch)
                hand_uv = (hu, hv)
                hand_px = (hcx, hcy)

            # 2) YOLO11 Real-Object Detection on GPU (lower threshold 0.15 only for explicit place_class)
            res = model(frame, conf=0.15, iou=0.50, verbose=False)[0]
            pick_candidates: list[tuple[float, float, float, float, tuple[int, int, int, int]]] = []
            dest_found_this_frame = False

            for box in res.boxes:
                cls_name = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                if cls_name in IGNORE_BG_CLASSES:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                area_ratio = ((x2 - x1) * (y2 - y1)) / float(w * h)
                # Drop tiny pixel noise (<1.0%) and huge background/monitor edges (>42%)
                if area_ratio < 0.010 or area_ratio > 0.42:
                    continue

                u = (x1 + x2) / (2.0 * w)
                v = (y1 + y2) / (2.0 * h)
                bh_norm = (y2 - y1) / float(h)

                if cls_name == intent.pick_class and conf >= 0.25:
                    pick_candidates.append((conf, u, v, bh_norm, (x1, y1, x2, y2)))
                elif intent.place_class and cls_name == intent.place_class and conf >= 0.15:
                    dest_found_this_frame = True
                    dest_samples.append((u, v))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 220, 95), 3)
                    cv2.putText(frame, f"DEST: {cls_name} {conf:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 220, 95), 2)
                elif conf >= 0.42 or (cls_name in intent.avoid_classes and conf >= 0.28):
                    all_scene_samples.append((cls_name, u, v, bh_norm))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (50, 60, 240), 2)
                    cv2.putText(frame, f"OBJ: {cls_name} {conf:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (50, 60, 240), 2)

            # 2b) Prompt-Guided HSV Color Fallback for PICK target (e.g. fluorescent highlighter or colored object!)
            if not pick_candidates and (intent.pick_class == "highlighter" or intent.pick_color):
                if intent.pick_class == "highlighter":
                    hl = _detect_any_highlighter(frame, preferred_color=intent.pick_color, avoid_color=intent.place_color)
                    if hl is not None:
                        hu2, hv2, hh2, hbox, detected_hl_col = hl
                        if intent.pick_color is None:
                            intent.pick_color = detected_hl_col
                        pick_candidates.append((0.88, hu2, hv2, hh2, hbox))
                elif intent.pick_color:
                    pb = _detect_color_blob(frame, intent.pick_color, min_ratio=0.004, max_ratio=0.25)
                    if pb is not None:
                        pu2, pv2, ph2, pbox = pb
                        pick_candidates.append((0.85, pu2, pv2, ph2, pbox))

            # 2c) Prompt-Guided HSV Color Fallback for DEST target (e.g. catches a flat 'red book'!)
            if not dest_found_this_frame and intent.place_color:
                blob = _detect_color_blob(frame, intent.place_color, exclude_uv=smooth_uv)
                if blob is not None:
                    bu, bv, bhn, (bx1, by1, bx2, by2) = blob
                    dest_samples.append((bu, bv))
                    lbl_cls = intent.place_class or f"{intent.place_color}_target"
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (60, 235, 110), 3)
                    cv2.putText(
                        frame,
                        f"DEST: {intent.place_color} {lbl_cls} (color)",
                        (bx1, max(20, by1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (60, 235, 110),
                        2,
                    )

            if len(pick_candidates) >= 2:
                multi_target_frames += 1

            obj_gripped = False
            grasp_reason = "OPEN"

            if pick_candidates:
                if smooth_uv is not None:
                    pu, pv = smooth_uv
                    chosen = min(pick_candidates, key=lambda c: math.hypot(c[1] - pu, c[2] - pv))
                else:
                    chosen = max(pick_candidates, key=lambda c: c[0])
                conf, raw_u, raw_v, bh_norm, raw_box = chosen

                # Reject impossible single-frame teleport jumps (>35% of frame in 1 frame)
                if smooth_uv is not None and math.hypot(raw_u - smooth_uv[0], raw_v - smooth_uv[1]) > 0.35:
                    u, v = smooth_uv
                    x1, y1, x2, y2 = map(int, smooth_box.tolist()) if smooth_box is not None else raw_box
                else:
                    # EMA temporal smoothing -> silky-smooth box & trajectory!
                    alpha = 0.38
                    if smooth_uv is None:
                        smooth_uv = (raw_u, raw_v)
                        smooth_box = np.array(raw_box, dtype=np.float64)
                    else:
                        smooth_uv = (alpha * raw_u + (1 - alpha) * smooth_uv[0], alpha * raw_v + (1 - alpha) * smooth_uv[1])
                        smooth_box = alpha * np.array(raw_box, dtype=np.float64) + (1 - alpha) * smooth_box
                    u, v = smooth_uv
                    x1, y1, x2, y2 = map(int, smooth_box.tolist())

                # Establish resting anchor from the first 4 stable detections of the object
                if anchor_uv is None:
                    anchor_samples.append((u, v))
                    if len(anchor_samples) >= 4:
                        anchor_uv = (
                            float(np.median([p[0] for p in anchor_samples])),
                            float(np.median([p[1] for p in anchor_samples])),
                        )

                disp_from_start = math.hypot(u - anchor_uv[0], v - anchor_uv[1]) if anchor_uv else 0.0
                step_motion = math.hypot(u - prev_obj_uv[0], v - prev_obj_uv[1]) if prev_obj_uv else 0.0
                hand_near_obj = (hand_uv is not None) and (math.hypot(hand_uv[0] - u, hand_uv[1] - v) < 0.16)
                prev_obj_uv = (u, v)

                # Fused grasp rule: object moved beyond threshold OR hand near moving object OR pinch!
                if disp_from_start > 0.045:
                    if step_motion > 0.008 or hand_near_obj or hand_pinch:
                        obj_gripped = True
                        still_frames_after_move = 0
                        ever_gripped = True
                        grasp_reason = "GRIPPED (OBJ MOVING)" if not hand_pinch else "GRIPPED (PINCH+OBJ)"
                    else:
                        still_frames_after_move += 1
                        if still_frames_after_move < 6:
                            obj_gripped = True
                            grasp_reason = "GRIPPED (SETTLING)"
                        else:
                            obj_gripped = False
                            grasp_reason = "RELEASED (SETTLED)"
                elif hand_pinch and hand_near_obj:
                    obj_gripped = True
                    ever_gripped = True
                    grasp_reason = "GRIPPED (PINCH)"

                target_track.append((elapsed, u, v, bh_norm, obj_gripped))
                cx, cy = int(u * w), int(v * h)
                trail_px.append((cx, cy, obj_gripped))
                if len(trail_px) > 180:
                    trail_px = trail_px[-180:]

                box_col = (0, 140, 255) if obj_gripped else (240, 170, 30)
                lbl = f"GRIPPED: {intent.pick_class}" if obj_gripped else f"PICK: {intent.pick_class} {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 3)
                cv2.putText(frame, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_col, 2)
                cv2.circle(frame, (cx, cy), 8, box_col, -1)
            elif hand_uv is not None:
                # Object temporarily occluded by hand while carrying -> keep tracking hand!
                if ever_gripped and still_frames_after_move < 6:
                    obj_gripped = True
                    grasp_reason = "GRIPPED (HAND CARRY)"
                elif hand_pinch:
                    obj_gripped = True
                    ever_gripped = True
                    grasp_reason = "GRIPPED (PINCH)"
                if hand_px is not None:
                    trail_px.append((hand_px[0], hand_px[1], obj_gripped))
                    if len(trail_px) > 180:
                        trail_px = trail_px[-180:]

            if hand_uv is not None:
                hand_track.append((elapsed, hand_uv[0], hand_uv[1], obj_gripped or hand_pinch))

            for i in range(1, len(trail_px)):
                p0, p1 = trail_px[i - 1], trail_px[i]
                col = (0, 140, 255) if p1[2] else (60, 235, 120)
                cv2.line(frame, (p0[0], p0[1]), (p1[0], p1[1]), col, 3)

            # Top HUD
            cv2.rectangle(frame, (0, 0), (w, 58), (15, 18, 24), -1)
            hud_col = (0, 165, 255) if obj_gripped else (80, 235, 120)
            cv2.putText(
                frame,
                f"LIVE {elapsed:.1f}s | {grasp_reason} | obj={len(target_track)} hand={len(hand_track)} | [SPACE/q] STOP",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                hud_col,
                2,
            )
            cv2.putText(
                frame,
                f"Prompt: pick={intent.pick_class} | dest={intent.place_class or 'moved end'} | avoid={intent.avoid_classes or 'auto'}",
                (10, 47),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (225, 230, 235),
                1,
            )
            cv2.imshow(win_name, frame)

            if annotated_out_path is not None and frame_counter % 2 == 0 and len(frames_rgb) < 450:
                frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord(" "), 27) or elapsed >= 180.0:
                break
    finally:
        reader.close()
        cv2.destroyAllWindows()
        landmarker.close()

    out_str = None
    if annotated_out_path is not None and frames_rgb:
        annotated_out_path.parent.mkdir(parents=True, exist_ok=True)
        est_fps = max(8, min(25, int(len(frames_rgb) / max(time.time() - t0, 0.5))))
        imageio.mimsave(annotated_out_path, frames_rgb, fps=est_fps)
        out_str = str(annotated_out_path)

    if len(target_track) < 3 and len(hand_track) < 4:
        raise RuntimeError(
            f"Could not track '{intent.pick_class}' or hand in enough frames. Keep object and hand visible."
        )

    # Prefer the real tracked object trajectory with fused displacement-based GRASP/RELEASE!
    waypoints: list[HandWaypoint] = []
    if len(target_track) >= 4:
        for t_s, u, v, _, gripped in target_track:
            rx, ry, rz = _uv_to_bench_xyz(u, v)
            waypoints.append(HandWaypoint(t=round(t_s, 2), x=rx, y=ry, z=rz, pinch_closed=gripped))
    else:
        for t_s, u, v, gripped in hand_track:
            rx, ry, rz = _uv_to_bench_xyz(u, v)
            waypoints.append(HandWaypoint(t=round(t_s, 2), x=rx, y=ry, z=rz, pinch_closed=gripped))

    if anchor_uv is not None:
        start_x, start_y, _ = _uv_to_bench_xyz(anchor_uv[0], anchor_uv[1])
    elif target_track:
        start_x, start_y, _ = _uv_to_bench_xyz(target_track[0][1], target_track[0][2])
    else:
        start_x, start_y = waypoints[0].x, waypoints[0].y

    if dest_samples:
        du = float(np.median([p[0] for p in dest_samples]))
        dv = float(np.median([p[1] for p in dest_samples]))
        end_x, end_y, _ = _uv_to_bench_xyz(du, dv)
        dest_id = f"dest_{intent.place_class.replace(' ', '_')}" if intent.place_class else "dest_zone"
        dest_label = f"Detected {intent.place_class.title()} Zone" if intent.place_class else "Demonstrated Drop Zone"
    else:
        end_x, end_y = waypoints[-1].x, waypoints[-1].y
        dest_id = "dest_drop_zone"
        dest_label = "Demonstrated Drop Zone"

    # Match pick & destination colors to prompt / detected highlighter color
    pick_color_rgb = COLOR_RGB_MAP.get(intent.pick_color or "", ROLE_COLORS_RGB["pickable"])
    if intent.pick_class == "highlighter" and not intent.pick_color:
        pick_color_rgb = COLOR_RGB_MAP["yellow"]
    dest_color = COLOR_RGB_MAP.get(intent.place_color or "", ROLE_COLORS_RGB["tray"])

    pick_id = f"real_{intent.pick_class.replace(' ', '_')}"
    scene_objects: list[WorkspaceObject] = [
        WorkspaceObject(
            id=pick_id,
            label=f"Detected {(intent.pick_color + ' ') if intent.pick_color else ''}{intent.pick_class.title()}",
            role="pickable",
            x=start_x,
            y=start_y,
            z=0.055,
            radius=0.036,
            height=0.11,
            fragile=intent.fragile,
            color_rgb=pick_color_rgb,
            mesh_kind=intent.pick_class,
        ),
        WorkspaceObject(
            id=dest_id,
            label=dest_label,
            role="tray",
            x=end_x,
            y=end_y,
            z=0.025,
            radius=0.075,
            height=0.03,
            color_rgb=dest_color,
            mesh_kind=intent.place_class or "tray",
        ),
    ]

    detected_summary = [f"PICK: {intent.pick_class} ({start_x:.2f}, {start_y:.2f})", f"DEST: {dest_label} ({end_x:.2f}, {end_y:.2f})"]

    # Add only STABLE distinct real object instances (>=6 frames, top 3 obstacles) -> zero flicker artifacts!
    clustered = _cluster_detections(all_scene_samples, merge_radius=0.12, min_frames=6)
    obs_counter = 0
    for cls_name, ou, ov, oh_norm, count in clustered:
        if obs_counter >= 3:
            break
        ox, oy, _ = _uv_to_bench_xyz(ou, ov)
        # Skip the primary picked object itself (already added at start_x, start_y) and its moved end spot
        if cls_name == intent.pick_class and (
            math.hypot(ox - start_x, oy - start_y) < 0.10 or math.hypot(ox - end_x, oy - end_y) < 0.10
        ):
            continue
        # Skip primary destination object (already added as tray at end_x, end_y)
        if intent.place_class and cls_name == intent.place_class and math.hypot(ox - end_x, oy - end_y) < 0.10:
            continue

        obs_counter += 1
        est_h = round(max(0.08, min(0.20, oh_norm * 0.42)), 3)
        role_val = "pickable" if cls_name == intent.pick_class else "obstacle"
        oid = f"real_{cls_name.replace(' ', '_')}_{obs_counter}"
        scene_objects.append(
            WorkspaceObject(
                id=oid,
                label=f"Detected {cls_name.title()} #{obs_counter}",
                role=role_val,  # type: ignore[arg-type]
                x=ox,
                y=oy,
                z=est_h * 0.5,
                radius=0.048,
                height=est_h,
                fragile=(cls_name == intent.pick_class and intent.fragile),
                color_rgb=ROLE_COLORS_RGB[role_val],
                mesh_kind=cls_name,
            )
        )
        detected_summary.append(f"{role_val.upper()}: {cls_name} #{obs_counter} ({ox:.2f}, {oy:.2f}, seen {count}x)")

    if multi_target_frames >= 3 and not any(o.role == "pickable" and o.id != pick_id for o in scene_objects):
        # Fallback if two identical objects were very close together -> still surface ambiguity!
        scene_objects.append(
            WorkspaceObject(
                id=f"{pick_id}_alt",
                label=f"Second Detected {intent.pick_class.title()}",
                role="pickable",
                x=start_x,
                y=round(start_y + 0.06, 3),
                z=0.055,
                radius=0.036,
                height=0.11,
                fragile=intent.fragile,
                color_rgb=(0.45, 0.35, 0.90),
                mesh_kind=intent.pick_class,
            )
        )
        detected_summary.append(f"AMBIGUITY: Multiple '{intent.pick_class}' instances seen on table!")

    dynamic_scene = WorkspaceScene(
        name=f"Dynamic Real-Table Cell ({intent.pick_class} -> {dest_label})",
        table_z=0.0,
        max_reach_m=0.74,
        min_reach_m=0.14,
        objects=scene_objects,
    )

    demo = DemoTrajectory(
        demo_id=f"yolo_{intent.pick_class.replace(' ', '_')}",
        title=f"YOLO11 Real-Object Demo: {intent.pick_class} -> {dest_label}",
        waypoints=waypoints,
        instruction=prompt,
        source="webcam",
    )
    return demo, dynamic_scene, intent, out_str, detected_summary
