"""Compiler & Calibrated Ambiguity Gate (Ask-Back) for Apprendista.

Turns a human hand trajectory (+ optional text hint) into:
  1. Calibrated ambiguity issues (KnowNo-style softmax confidence vs threshold tau)
  2. Human-readable, parametric RobotProgram (with KUKA KRL export) once clear/resolved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .schema import (
    AmbiguityIssue,
    DemoTrajectory,
    HandWaypoint,
    ProgramStep,
    RobotProgram,
    WorkspaceObject,
    WorkspaceScene,
)


def default_sme_scene() -> WorkspaceScene:
    """Standard tabletop cobot cell modeled on KUKA LBR iisy 6 + Zimmer gripper (vials/kitting)."""
    return WorkspaceScene(
        name="SME Kitting Cell — KUKA LBR iisy 6 + Zimmer Gripper",
        table_z=0.0,
        max_reach_m=0.72,
        min_reach_m=0.14,
        objects=[
            WorkspaceObject(
                id="vial_blue",
                label="Blue Vial Batch (Fragile)",
                role="pickable",
                x=0.38,
                y=-0.24,
                z=0.05,
                radius=0.035,
                height=0.09,
                fragile=True,
                color_rgb=(0.15, 0.45, 0.92),
            ),
            WorkspaceObject(
                id="part_steel",
                label="Steel Bracket #A4",
                role="pickable",
                x=0.42,
                y=-0.12,
                z=0.04,
                radius=0.04,
                height=0.06,
                fragile=False,
                color_rgb=(0.55, 0.58, 0.64),
            ),
            WorkspaceObject(
                id="tray_ok",
                label="Green OK Tray (Right)",
                role="tray",
                x=0.40,
                y=0.26,
                z=0.025,
                radius=0.075,
                height=0.03,
                color_rgb=(0.18, 0.72, 0.36),
            ),
            WorkspaceObject(
                id="tray_qc",
                label="Yellow QC Tray (Left-Adjacent)",
                role="tray",
                x=0.29,
                y=0.17,
                z=0.025,
                radius=0.07,
                height=0.03,
                color_rgb=(0.92, 0.74, 0.14),
            ),
            WorkspaceObject(
                id="fixture_pillar",
                label="Center Inspection Fixture (Obstacle)",
                role="obstacle",
                x=0.40,
                y=0.02,
                z=0.09,
                radius=0.055,
                height=0.18,
                color_rgb=(0.86, 0.22, 0.22),
            ),
            WorkspaceObject(
                id="human_loading_zone",
                label="Operator Loading Zone",
                role="human_zone",
                x=0.18,
                y=0.34,
                z=0.06,
                radius=0.09,
                height=0.12,
                color_rgb=(0.95, 0.50, 0.10),
            ),
        ],
    )


def _softmax_from_distances(dists: dict[str, float], temperature: float = 0.065) -> dict[str, float]:
    """Convert 2D Euclidean distances (meters) into calibrated candidate probabilities."""
    if not dists:
        return {}
    min_d = min(dists.values())
    logits = {k: -(v - min_d) / max(temperature, 1e-4) for k, v in dists.items()}
    exps = {k: math.exp(v) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: round(v / total, 3) for k, v in sorted(exps.items(), key=lambda kv: -kv[1])}


def _segment_trajectory(demo: DemoTrajectory) -> tuple[HandWaypoint, HandWaypoint, float]:
    """Extract (pick_wp, place_wp, transit_peak_z) from a demonstrated hand trajectory."""
    wps = demo.waypoints
    if len(wps) < 2:
        raise ValueError("Demonstration needs at least 2 waypoints.")

    closed_indices = [i for i, w in enumerate(wps) if w.pinch_closed]
    if closed_indices:
        pick_idx = closed_indices[0]
        place_idx = closed_indices[-1]
        if place_idx == pick_idx and place_idx + 1 < len(wps):
            place_idx = len(wps) - 1
    else:
        # Fallback when pinch state wasn't toggled: use start low point and end low point
        mid = len(wps) // 2
        pick_idx = int(np.argmin([w.z for w in wps[: max(1, mid)]]))
        place_idx = mid + int(np.argmin([w.z for w in wps[mid:]]))

    lo, hi = min(pick_idx, place_idx), max(pick_idx, place_idx)
    transit_slice = wps[lo : hi + 1] if hi > lo else wps
    transit_peak_z = max(w.z for w in transit_slice)
    return wps[pick_idx], wps[place_idx], float(transit_peak_z)


def _min_obstacle_vertical_margin(
    demo: DemoTrajectory, obstacles: list[WorkspaceObject]
) -> tuple[WorkspaceObject | None, float]:
    """Compute smallest clearance above obstacles along demonstrated XY path."""
    worst_obs: WorkspaceObject | None = None
    worst_margin = 999.0
    for obs in obstacles:
        obs_top_z = obs.z + obs.height * 0.5
        for wp in demo.waypoints:
            xy_dist = math.hypot(wp.x - obs.x, wp.y - obs.y)
            if xy_dist < (obs.radius + 0.08):
                margin = wp.z - obs_top_z
                if margin < worst_margin:
                    worst_margin = margin
                    worst_obs = obs
    return worst_obs, worst_margin


@dataclass
class CompileOutput:
    ambiguities: list[AmbiguityIssue]
    program: RobotProgram | None
    pick_xyz_raw: tuple[float, float, float]
    place_xyz_raw: tuple[float, float, float]
    transit_z_raw: float


def compile_demonstration(
    demo: DemoTrajectory,
    scene: WorkspaceScene,
    answers: dict[str, str] | None = None,
    confidence_threshold: float = 0.78,
) -> CompileOutput:
    """Compile a human demonstration into ambiguities (ask-back) and/or a verified-ready RobotProgram."""
    answers = answers or {}
    pick_wp, place_wp, transit_peak_z = _segment_trajectory(demo)

    pickables = [o for o in scene.objects if o.role == "pickable"]
    trays = [o for o in scene.objects if o.role == "tray"]
    obstacles = [o for o in scene.objects if o.role == "obstacle"]

    obj_by_id = {o.id: o for o in scene.objects}
    ambiguities: list[AmbiguityIssue] = []

    # --- 1. Pick target grounding & ambiguity check ---
    pick_dists = {o.id: math.hypot(pick_wp.x - o.x, pick_wp.y - o.y) for o in pickables}
    pick_probs = _softmax_from_distances(pick_dists)
    top_pick_id = next(iter(pick_probs)) if pick_probs else ""
    top_pick_p = pick_probs.get(top_pick_id, 0.0)
    min_pick_d = pick_dists.get(top_pick_id, 999.0)

    if "pick_target" in answers and answers["pick_target"] in obj_by_id:
        chosen_pick = obj_by_id[answers["pick_target"]]
        pick_xyz = (chosen_pick.x, chosen_pick.y, chosen_pick.z + chosen_pick.height * 0.5)
        pick_label = chosen_pick.id
    elif min_pick_d > 0.18:
        # Operator pointed to a custom raw tabletop coordinate far from known parts (keep raw coordinate for sim check!)
        chosen_pick = None
        pick_xyz = (pick_wp.x, pick_wp.y, max(0.04, pick_wp.z))
        pick_label = "custom_pick_point"
    else:
        if top_pick_p < confidence_threshold and len(pickables) >= 2:
            ranked = list(pick_probs.items())[:2]
            opts = [f"{obj_by_id[k].label} ({int(p*100)}%)" for k, p in ranked]
            vals = [k for k, _ in ranked]
            ambiguities.append(
                AmbiguityIssue(
                    id="pick_target",
                    kind="AMBIGUOUS_PICK_TARGET",
                    confidence=top_pick_p,
                    threshold=confidence_threshold,
                    question="Two parts are close to your pick point. Which part should the cobot grasp?",
                    options=opts,
                    option_values=vals,
                    candidates_debug=pick_probs,
                )
            )
        chosen_pick = obj_by_id[top_pick_id]
        pick_xyz = (chosen_pick.x, chosen_pick.y, chosen_pick.z + chosen_pick.height * 0.5)
        pick_label = chosen_pick.id

    # --- 2. Perspective ambiguity in spoken/written instruction ("left"/"right") ---
    instr_lower = demo.instruction.lower()
    has_relative_side = any(w in instr_lower for w in ("left", "right", "sinistra", "destra"))
    has_frame_spec = any(w in instr_lower for w in ("operator", "robot", "operatore", "base", "green", "yellow", "ok", "qc"))
    if has_relative_side and not has_frame_spec and "perspective" not in answers:
        ambiguities.append(
            AmbiguityIssue(
                id="perspective",
                kind="PERSPECTIVE_AMBIGUITY",
                confidence=0.50,
                threshold=confidence_threshold,
                question=(
                    f'Your instruction says "{demo.instruction}" using a relative direction. '
                    "Which destination tray do you mean?"
                ),
                options=[t.label for t in trays],
                option_values=[t.id for t in trays],
                candidates_debug={t.id: round(1.0 / len(trays), 2) for t in trays},
            )
        )

    # --- 3. Place tray grounding & ambiguity check ---
    place_dists = {o.id: math.hypot(place_wp.x - o.x, place_wp.y - o.y) for o in trays}
    place_probs = _softmax_from_distances(place_dists)
    top_place_id = next(iter(place_probs)) if place_probs else ""
    top_place_p = place_probs.get(top_place_id, 0.0)
    min_place_d = place_dists.get(top_place_id, 999.0)

    resolved_tray_id = answers.get("place_target") or answers.get("perspective")
    if resolved_tray_id and resolved_tray_id in obj_by_id:
        chosen_tray = obj_by_id[resolved_tray_id]
        place_xyz = (chosen_tray.x, chosen_tray.y, chosen_tray.z + chosen_tray.height + 0.03)
        place_label = chosen_tray.id
    elif min_place_d > 0.16:
        # Custom raw coordinate (e.g., intentionally outside reach or inside human zone to test sim verifier!)
        chosen_tray = None
        place_xyz = (place_wp.x, place_wp.y, max(0.05, place_wp.z))
        place_label = "custom_place_point"
    else:
        if top_place_p < confidence_threshold and len(trays) >= 2 and "perspective" not in [a.id for a in ambiguities]:
            ranked = list(place_probs.items())[:2]
            opts = [f"{obj_by_id[k].label} ({int(p*100)}%)" for k, p in ranked]
            vals = [k for k, _ in ranked]
            ambiguities.append(
                AmbiguityIssue(
                    id="place_target",
                    kind="AMBIGUOUS_PLACE_TARGET",
                    confidence=top_place_p,
                    threshold=confidence_threshold,
                    question="Release point sits between two trays. Which tray is the intended target?",
                    options=opts,
                    option_values=vals,
                    candidates_debug=place_probs,
                )
            )
        chosen_tray = obj_by_id[top_place_id]
        place_xyz = (chosen_tray.x, chosen_tray.y, chosen_tray.z + chosen_tray.height + 0.03)
        place_label = chosen_tray.id

    # --- 4. Transit clearance ambiguity over obstacle ---
    worst_obs, margin_m = _min_obstacle_vertical_margin(demo, obstacles)
    safe_transit_z = max(transit_peak_z, 0.14)
    if "clearance_mode" in answers:
        if answers["clearance_mode"] == "auto_lift":
            safe_transit_z = max(0.32, (worst_obs.z + worst_obs.height * 0.5 + 0.14) if worst_obs else 0.32)
        else:
            safe_transit_z = max(0.08, transit_peak_z)
    elif worst_obs is not None and 0.0 <= margin_m < 0.08:
        # Borderline low clearance (not a direct collision, but ambiguous safety margin!)
        ambiguities.append(
            AmbiguityIssue(
                id="clearance_mode",
                kind="LOW_OBSTACLE_CLEARANCE",
                confidence=0.62,
                threshold=confidence_threshold,
                question=(
                    f"Your hand passed only {margin_m * 100:.1f} cm above '{worst_obs.label}'. "
                    "Add automatic +15 cm safe lift clearance?"
                ),
                options=[
                    "Yes — add +15 cm safe transit lift (Recommended)",
                    "No — keep demonstrated transit height",
                ],
                option_values=["auto_lift", "keep_raw"],
                candidates_debug={"auto_lift": 0.62, "keep_raw": 0.38},
            )
        )

    # --- 5. Fragile part speed check ---
    is_fragile = bool(chosen_pick and chosen_pick.fragile)
    speed_mentioned = any(w in instr_lower for w in ("slow", "gentle", "fast", "piano", "veloce", "30%", "fragil"))
    if "speed_mode" in answers:
        speed_pct = 30 if answers["speed_mode"] == "slow_30" else 80
    elif is_fragile and not speed_mentioned:
        speed_pct = 30
        ambiguities.append(
            AmbiguityIssue(
                id="speed_mode",
                kind="FRAGILE_SPEED_UNSPECIFIED",
                confidence=0.55,
                threshold=confidence_threshold,
                question=f"'{chosen_pick.label}' is marked fragile. Which cobot speed should we compile?",
                options=["30% Collaborative / Fragile Speed (Recommended)", "80% Standard Cycle Speed"],
                option_values=["slow_30", "std_80"],
                candidates_debug={"slow_30": 0.55, "std_80": 0.45},
            )
        )
    else:
        speed_pct = 30 if (is_fragile or "slow" in instr_lower or "piano" in instr_lower) else 70

    # Build the readable program (even if ambiguities exist, we keep it gated when ambiguities is non-empty)
    approach_z = max(pick_xyz[2] + 0.12, safe_transit_z)
    place_above_z = max(place_xyz[2] + 0.12, safe_transit_z)
    mid_x = 0.5 * (pick_xyz[0] + place_xyz[0])
    mid_y = 0.5 * (pick_xyz[1] + place_xyz[1])

    steps = [
        ProgramStep(line_no=1, op="HOME", target_name="HOME", xyz=(0.35, 0.0, 0.42), speed_pct=60, gripper="OPEN", comment="Safe start pose"),
        ProgramStep(line_no=2, op="APPROACH", target_name=pick_label, xyz=(pick_xyz[0], pick_xyz[1], approach_z), speed_pct=speed_pct, gripper="OPEN", comment="Align above part"),
        ProgramStep(line_no=3, op="MOVE_DOWN", target_name=pick_label, xyz=pick_xyz, speed_pct=max(20, speed_pct // 2), gripper="OPEN", comment="Linear descent"),
        ProgramStep(line_no=4, op="GRASP", target_name=pick_label, xyz=pick_xyz, speed_pct=20, gripper="CLOSE", comment="Close Zimmer parallel gripper"),
        ProgramStep(line_no=5, op="LIFT", target_name=pick_label, xyz=(pick_xyz[0], pick_xyz[1], safe_transit_z), speed_pct=speed_pct, gripper="CLOSE", comment="Retract vertically"),
        ProgramStep(line_no=6, op="MOVE_SAFE", target_name="TRANSIT_MID", xyz=(mid_x, mid_y, safe_transit_z), speed_pct=speed_pct, gripper="CLOSE", comment="Transit across workcell"),
        ProgramStep(line_no=7, op="APPROACH", target_name=place_label, xyz=(place_xyz[0], place_xyz[1], place_above_z), speed_pct=speed_pct, gripper="CLOSE", comment="Align above destination"),
        ProgramStep(line_no=8, op="PLACE", target_name=place_label, xyz=place_xyz, speed_pct=max(20, speed_pct // 2), gripper="CLOSE", comment="Linear placement"),
        ProgramStep(line_no=9, op="RELEASE", target_name=place_label, xyz=place_xyz, speed_pct=20, gripper="OPEN", comment="Release part"),
        ProgramStep(line_no=10, op="HOME", target_name="HOME", xyz=(0.35, 0.0, 0.42), speed_pct=60, gripper="OPEN", comment="Return to safe home"),
    ]

    program = RobotProgram(
        program_name=f"job_{demo.demo_id}",
        pick_object=pick_label,
        place_tray=place_label,
        speed_pct=speed_pct,
        safe_transit_z=round(safe_transit_z, 3),
        steps=steps,
        resolved_answers=dict(answers),
    )

    return CompileOutput(
        ambiguities=ambiguities,
        program=program,
        pick_xyz_raw=(pick_wp.x, pick_wp.y, pick_wp.z),
        place_xyz_raw=(place_wp.x, place_wp.y, place_wp.z),
        transit_z_raw=transit_peak_z,
    )
