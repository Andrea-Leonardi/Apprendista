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
                y=-0.16,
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
    confidence_threshold: float = 0.75,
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

    # --- 4. Transit clearance & obstacle routing ambiguity ---
    worst_obs, margin_m = _min_obstacle_vertical_margin(demo, obstacles)
    route_mode = "direct"
    safe_transit_z = max(transit_peak_z, 0.14)

    if "clearance_mode" in answers:
        if answers["clearance_mode"] == "auto_lift":
            safe_transit_z = max(0.34, (worst_obs.z + worst_obs.height * 0.5 + 0.14) if worst_obs else 0.34)
            route_mode = "lift_over"
        elif answers["clearance_mode"] == "detour_front":
            safe_transit_z = max(0.22, transit_peak_z)
            route_mode = "detour_front"
        else:
            safe_transit_z = max(0.08, transit_peak_z)
            route_mode = "direct"
    elif worst_obs is not None and 0.0 <= margin_m < 0.08:
        ambiguities.append(
            AmbiguityIssue(
                id="clearance_mode",
                kind="LOW_OBSTACLE_CLEARANCE",
                confidence=0.62,
                threshold=confidence_threshold,
                question=(
                    f"Your path passed only {margin_m * 100:.1f} cm above '{worst_obs.label}'. "
                    "How should the cobot clear this obstacle?"
                ),
                options=[
                    "Lift vertically +15 cm over the obstacle (Recommended)",
                    "Route around the obstacle laterally (+2 waypoint detour)",
                    "Keep demonstrated transit height (risky)",
                ],
                option_values=["auto_lift", "detour_front", "keep_raw"],
                candidates_debug={"auto_lift": 0.62, "detour_front": 0.25, "keep_raw": 0.13},
            )
        )
    elif demo.source == "webcam" and worst_obs is not None:
        # On live camera demos with a real obstacle, always confirm obstacle clearing strategy!
        ambiguities.append(
            AmbiguityIssue(
                id="clearance_mode",
                kind="OBSTACLE_STRATEGY",
                confidence=0.64,
                threshold=confidence_threshold,
                question=f"Real obstacle '{worst_obs.label}' detected along the bench. How should the KUKA arm avoid it?",
                options=[
                    "Lift high over the obstacle (+15 cm clearance, Recommended)",
                    "Detour laterally around the obstacle (+2 MOVE_VIA waypoints)",
                    "Follow raw demonstrated height",
                ],
                option_values=["auto_lift", "detour_front", "keep_raw"],
                candidates_debug={"auto_lift": 0.64, "detour_front": 0.26, "keep_raw": 0.10},
            )
        )

    # --- 5. Fragile / grip speed check ---
    is_fragile = bool(chosen_pick and chosen_pick.fragile)
    speed_mentioned = any(w in instr_lower for w in ("slow", "gentle", "fast", "piano", "veloce", "30%", "fragil"))
    if "speed_mode" in answers:
        speed_pct = 30 if answers["speed_mode"] == "slow_30" else 75
    elif (is_fragile or demo.source == "webcam") and not speed_mentioned:
        speed_pct = 30 if is_fragile else 60
        ambiguities.append(
            AmbiguityIssue(
                id="speed_mode",
                kind="FRAGILE_SPEED_UNSPECIFIED",
                confidence=0.55,
                threshold=confidence_threshold,
                question=f"Grip force & cycle speed for '{pick_label}' were not specified. Which profile should we compile?",
                options=[
                    "30% Collaborative / Gentle Grip + Grip Verify (Recommended for fragile parts)",
                    "75% Standard Industrial Cycle Speed",
                ],
                option_values=["slow_30", "std_75"],
                candidates_debug={"slow_30": 0.55, "std_75": 0.45},
            )
        )
    else:
        speed_pct = 30 if (is_fragile or "slow" in instr_lower or "piano" in instr_lower or "gentle" in instr_lower) else 70

    # --- 6. Release dwell / stabilization & Batch Loop (triggered on live demos for thorough shop-floor sign-off!) ---
    add_stabilize_wait = False
    batch_loop = False
    if demo.source == "webcam":
        if "release_dwell" not in answers:
            ambiguities.append(
                AmbiguityIssue(
                    id="release_dwell",
                    kind="RELEASE_DWELL_UNSPECIFIED",
                    confidence=0.58,
                    threshold=confidence_threshold,
                    question=f"Before opening the gripper at '{place_label}', should the cobot pause 0.5 s to stabilize?",
                    options=[
                        "Yes — add WAIT(0.5s) before release (prevents tipping)",
                        "No — release immediately on arrival (faster cycle)",
                    ],
                    option_values=["wait_05", "no_wait"],
                    candidates_debug={"wait_05": 0.58, "no_wait": 0.42},
                )
            )
        else:
            add_stabilize_wait = answers["release_dwell"] == "wait_05"

        if "cycle_mode" not in answers:
            ambiguities.append(
                AmbiguityIssue(
                    id="cycle_mode",
                    kind="CYCLE_MODE_UNSPECIFIED",
                    confidence=0.52,
                    threshold=confidence_threshold,
                    question="How should this KUKA program execute on the line?",
                    options=[
                        "Single verified run & return to HOME",
                        "Continuous batch loop (repeat until stop signal)",
                    ],
                    option_values=["single", "batch_loop"],
                    candidates_debug={"single": 0.52, "batch_loop": 0.48},
                )
            )
        else:
            batch_loop = answers["cycle_mode"] == "batch_loop"

    # --- 7. Dynamic Variable-Length Program Synthesis (number of steps adapts to actual task!) ---
    approach_z = max(pick_xyz[2] + 0.12, safe_transit_z)
    place_above_z = max(place_xyz[2] + 0.12, safe_transit_z)
    mid_x = 0.5 * (pick_xyz[0] + place_xyz[0])
    mid_y = 0.5 * (pick_xyz[1] + place_xyz[1])

    steps: list[ProgramStep] = []

    def add_step(
        op: str,
        target_name: str,
        xyz: tuple[float, float, float],
        vel: int,
        gripper: str = "KEEP",
        dwell_s: float = 0.0,
        comment: str = "",
    ) -> None:
        steps.append(
            ProgramStep(
                line_no=len(steps) + 1,
                op=op,  # type: ignore[arg-type]
                target_name=target_name,
                xyz=(round(xyz[0], 3), round(xyz[1], 3), round(xyz[2], 3)),
                speed_pct=vel,
                gripper=gripper,  # type: ignore[arg-type]
                dwell_s=dwell_s,
                comment=comment,
            )
        )

    add_step("HOME", "HOME", (0.35, 0.0, 0.42), 60, "OPEN", comment="Safe start pose")
    add_step("APPROACH", pick_label, (pick_xyz[0], pick_xyz[1], approach_z), speed_pct, "OPEN", comment="Align above pick target")
    add_step("MOVE_DOWN", pick_label, pick_xyz, max(20, speed_pct // 2), "OPEN", comment="Linear descent to part")
    add_step("GRASP", pick_label, pick_xyz, 20, "CLOSE", comment="Close Zimmer parallel gripper")

    # Add grip verification step for fragile parts or collaborative 30% mode
    if is_fragile or answers.get("speed_mode") == "slow_30":
        add_step("VERIFY_GRIP", pick_label, pick_xyz, 20, "CLOSE", comment="Confirm part grasped via stroke/torque")

    add_step("LIFT", pick_label, (pick_xyz[0], pick_xyz[1], safe_transit_z), speed_pct, "CLOSE", comment="Retract vertically")

    # Dynamic transit segment: detour laterally, lift over obstacle, extract extra demonstrated turns, or direct!
    if route_mode == "detour_front" and worst_obs is not None:
        detour_x = max(0.24, worst_obs.x - 0.16)
        add_step("MOVE_VIA", "DETOUR_ENTRY", (detour_x, pick_xyz[1] * 0.5, safe_transit_z), speed_pct, "CLOSE", comment="Lateral detour around obstacle (entry)")
        add_step("MOVE_VIA", "DETOUR_EXIT", (detour_x, place_xyz[1] * 0.5, safe_transit_z), speed_pct, "CLOSE", comment="Lateral detour around obstacle (exit)")
    elif worst_obs is not None or math.hypot(place_xyz[0] - pick_xyz[0], place_xyz[1] - pick_xyz[1]) > 0.25:
        add_step("MOVE_SAFE", "TRANSIT_MID", (mid_x, mid_y, safe_transit_z), speed_pct, "CLOSE", comment="Clear obstacle across workcell")
    else:
        # Short direct unobstructed hop -> skip unnecessary mid transit waypoint!
        pass

    # If the live user made a multi-bend trajectory with an intentional mid-air stop, keep 1 extra VIA waypoint
    if demo.source == "webcam" and len(demo.waypoints) >= 12 and route_mode != "detour_front":
        q3_wp = demo.waypoints[len(demo.waypoints) * 2 // 3]
        if abs(q3_wp.z - safe_transit_z) > 0.06 and q3_wp.z > 0.16:
            add_step("MOVE_VIA", "USER_VIA_PT", (q3_wp.x, q3_wp.y, max(q3_wp.z, safe_transit_z)), speed_pct, "CLOSE", comment="Preserved operator intermediate bend")

    add_step("APPROACH", place_label, (place_xyz[0], place_xyz[1], place_above_z), speed_pct, "CLOSE", comment="Align above destination")
    add_step("PLACE", place_label, place_xyz, max(20, speed_pct // 2), "CLOSE", comment="Linear placement")

    if add_stabilize_wait:
        add_step("WAIT", place_label, place_xyz, 20, "CLOSE", dwell_s=0.5, comment="Stabilize part before release")

    add_step("RELEASE", place_label, place_xyz, 20, "OPEN", comment="Release part cleanly")
    if not batch_loop:
        add_step("HOME", "HOME", (0.35, 0.0, 0.42), 60, "OPEN", comment="Return to safe home")

    program = RobotProgram(
        program_name=f"job_{demo.demo_id}",
        pick_object=pick_label,
        place_tray=place_label,
        speed_pct=speed_pct,
        safe_transit_z=round(safe_transit_z, 3),
        batch_loop=batch_loop,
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
