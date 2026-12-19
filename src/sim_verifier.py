"""Real 3D 6-DoF KUKA LBR iisy-inspired MuJoCo Simulator & Deterministic Program Verifier.

Performs 100% offline deterministic verification of a RobotProgram:
  - Reachability (workspace envelope + Jacobian DLS IK residual)
  - Joint limits (A1..A6 utilization)
  - Real MuJoCo geometric collision detection (robot links/gripper vs obstacles & bench)
  - Human loading-zone intrusion check
  - Renders an annotated 3D MP4 replay with live PASS/FAIL HUD and active program line.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from .schema import ProgramStep, RobotProgram, SimCheckResult, SimViolation, WorkspaceScene


def build_kuka_cell_mjcf(scene: WorkspaceScene) -> str:
    """Generate a self-contained MuJoCo MJCF model of a 6-DoF KUKA LBR iisy + Zimmer gripper cell."""
    obj_geoms = []
    for o in scene.objects:
        r, g, b = o.color_rgb
        if o.role == "obstacle":
            obj_geoms.append(
                f'    <geom name="obs_{o.id}" type="cylinder" pos="{o.x:.3f} {o.y:.3f} {o.z:.3f}" '
                f'size="{o.radius:.3f} {o.height * 0.5:.3f}" rgba="{r:.2f} {g:.2f} {b:.2f} 1" '
                f'contype="1" conaffinity="1"/>'
            )
        elif o.role == "human_zone":
            # Visual translucent zone (checked analytically + via clearance)
            obj_geoms.append(
                f'    <geom name="hzone_{o.id}" type="cylinder" pos="{o.x:.3f} {o.y:.3f} 0.005" '
                f'size="{o.radius:.3f} 0.005" rgba="{r:.2f} {g:.2f} {b:.2f} 0.45" '
                f'contype="0" conaffinity="0"/>'
            )
        elif o.role == "tray":
            obj_geoms.append(
                f'    <geom name="tray_{o.id}" type="box" pos="{o.x:.3f} {o.y:.3f} {o.z:.3f}" '
                f'size="{o.radius:.3f} {o.radius:.3f} {o.height * 0.5:.3f}" '
                f'rgba="{r:.2f} {g:.2f} {b:.2f} 0.9" contype="0" conaffinity="0"/>'
            )
        else:
            obj_geoms.append(
                f'    <geom name="part_{o.id}" type="cylinder" pos="{o.x:.3f} {o.y:.3f} {o.z:.3f}" '
                f'size="{o.radius * 0.65:.3f} {o.height * 0.5:.3f}" '
                f'rgba="{r:.2f} {g:.2f} {b:.2f} 1" contype="0" conaffinity="0"/>'
            )

    objects_xml = "\n".join(obj_geoms)

    return f"""<mujoco model="kuka_lbr_iisy_cell">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.35 0.35 0.38" specular="0.25 0.25 0.25"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.90 0.92 0.94" rgb2="0.82 0.85 0.88"/>
    <material name="bench_mat" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <material name="kuka_white" rgba="0.93 0.94 0.96 1"/>
    <material name="kuka_orange" rgba="1.00 0.38 0.05 1"/>
    <material name="kuka_dark" rgba="0.18 0.20 0.24 1"/>
  </asset>

  <worldbody>
    <light pos="0.6 -0.8 1.6" dir="-0.2 0.4 -1" diffuse="0.85 0.85 0.85"/>
    <camera name="cell_cam" pos="1.15 -0.78 0.86" xyaxes="0.58 0.81 0 -0.44 0.32 0.84"/>

    <!-- Workcell Tabletop -->
    <geom name="table_top" type="box" pos="0.35 0 -0.025" size="0.65 0.55 0.025"
          material="bench_mat" contype="1" conaffinity="1"/>

    <!-- Scene Objects -->
{objects_xml}

    <!-- Target marker (visual only) -->
    <site name="target_marker" pos="0.35 0 0.30" size="0.015" rgba="0.1 0.85 0.3 0.7"/>

    <!-- KUKA LBR iisy 6-DoF Cobot Pedestal & Chain -->
    <body name="robot_base" pos="0 0 0">
      <geom name="robot_pedestal" type="cylinder" pos="0 0 0.07" size="0.075 0.07"
            material="kuka_dark" contype="0" conaffinity="0"/>

      <!-- A1: Waist rotation (Z) -->
      <body name="link1" pos="0 0 0.14">
        <joint name="A1" type="hinge" axis="0 0 1" range="-3.22 3.22"/>
        <geom name="robot_j1" type="cylinder" pos="0 0 0.04" size="0.058 0.045"
              material="kuka_orange" contype="0" conaffinity="0"/>

        <!-- A2: Shoulder pitch (Y) -->
        <body name="link2" pos="0 0 0.08">
          <joint name="A2" type="hinge" axis="0 1 0" range="-2.44 2.44"/>
          <geom name="robot_upper_arm" type="capsule" fromto="0 0 0 0 0 0.34" size="0.040"
                material="kuka_white" contype="1" conaffinity="1"/>
          <geom name="robot_j2_cap" type="sphere" pos="0 0 0" size="0.050"
                material="kuka_orange" contype="0" conaffinity="0"/>

          <!-- A3: Elbow pitch (Y) -->
          <body name="link3" pos="0 0 0.34">
            <joint name="A3" type="hinge" axis="0 1 0" range="-2.61 2.61"/>
            <geom name="robot_forearm" type="capsule" fromto="0 0 0 0 0 0.32" size="0.033"
                  material="kuka_white" contype="1" conaffinity="1"/>
            <geom name="robot_j3_cap" type="sphere" pos="0 0 0" size="0.044"
                  material="kuka_orange" contype="0" conaffinity="0"/>

            <!-- A4: Forearm roll (Z) -->
            <body name="link4" pos="0 0 0.32">
              <joint name="A4" type="hinge" axis="0 0 1" range="-3.05 3.05"/>
              <geom name="robot_j4" type="cylinder" pos="0 0 0.02" size="0.030 0.025"
                    material="kuka_dark" contype="1" conaffinity="1"/>

              <!-- A5: Wrist pitch (Y) -->
              <body name="link5" pos="0 0 0.045">
                <joint name="A5" type="hinge" axis="0 1 0" range="-1.92 1.92"/>
                <geom name="robot_wrist" type="capsule" fromto="0 0 0 0 0 0.065" size="0.024"
                      material="kuka_orange" contype="1" conaffinity="1"/>

                <!-- A6: Flange + Zimmer Parallel Gripper -->
                <body name="link6" pos="0 0 0.065">
                  <joint name="A6" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                  <geom name="robot_gripper_body" type="box" pos="0 0 0.022" size="0.028 0.018 0.018"
                        material="kuka_dark" contype="1" conaffinity="1"/>
                  <geom name="robot_finger_l" type="box" pos="0.016 0 0.052" size="0.005 0.009 0.018"
                        material="kuka_white" contype="1" conaffinity="1"/>
                  <geom name="robot_finger_r" type="box" pos="-0.016 0 0.052" size="0.005 0.009 0.018"
                        material="kuka_white" contype="1" conaffinity="1"/>
                  <site name="ee_site" pos="0 0 0.068" size="0.010" rgba="0.1 0.9 0.9 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _solve_ik_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_site_id: int,
    target_xyz: np.ndarray,
    q_init: np.ndarray,
    max_iters: int = 45,
) -> tuple[np.ndarray, float]:
    """Damped Least-Squares 6-DoF IK using MuJoCo analytical Jacobian, with soft downward-tool bias."""
    q = q_init.copy()
    q_low = model.jnt_range[:, 0]
    q_high = model.jnt_range[:, 1]
    jacp = np.zeros((3, model.nv), dtype=np.float64)

    for _ in range(max_iters):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        ee_pos = data.site_xpos[ee_site_id].copy()
        err = target_xyz - ee_pos
        dist = float(np.linalg.norm(err))
        if dist < 0.003:
            break
        mujoco.mj_jacSite(model, data, jacp, None, ee_site_id)
        jjt = jacp @ jacp.T + (0.045**2) * np.eye(3)
        dq = jacp.T @ np.linalg.solve(jjt, err)
        # Gentle nullspace posture regularization to keep elbow up and away from bench
        q_pref = np.array([math.atan2(target_xyz[1], max(target_xyz[0], 0.05)), 0.55, 1.05, 0.0, 1.15, 0.0])
        dq += 0.03 * (q_pref - q)
        q = np.clip(q + 0.65 * dq, q_low, q_high)

    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    final_err = float(np.linalg.norm(target_xyz - data.site_xpos[ee_site_id]))
    return q, final_err


def _draw_sim_hud(
    frame_rgb: np.ndarray,
    step: ProgramStep,
    status_ok: bool,
    violation_msg: str,
    clearance_cm: float,
    joint_util: float,
) -> np.ndarray:
    """Overlay crisp engineering HUD on the MuJoCo 3D rendered frame."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (18, 22, 28), -1)
    bgr = cv2.addWeighted(overlay, 0.84, bgr, 0.16, 0)

    badge_color = (60, 210, 95) if status_ok else (45, 55, 240)
    badge_text = "SIM CHECK: PASS" if status_ok else "SIM CHECK: FAIL"
    cv2.putText(bgr, badge_text, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_color, 2, cv2.LINE_AA)
    cv2.putText(
        bgr,
        f"L{step.line_no:02d} {step.op} -> {step.target_name} ({step.speed_pct}%)",
        (220, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    bottom_line = (
        violation_msg[:74]
        if violation_msg
        else f"Clearance: {clearance_cm:.1f} cm | Max joint util: {joint_util:.0f}% | Gripper: {step.gripper}"
    )
    cv2.putText(bgr, bottom_line, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, badge_color if violation_msg else (195, 205, 215), 1, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def verify_program_in_mujoco(
    program: RobotProgram,
    scene: WorkspaceScene,
    render_video_path: Path | None = None,
) -> SimCheckResult:
    """Deterministically execute and check every line of a RobotProgram inside MuJoCo."""
    mjcf = build_kuka_cell_mjcf(scene)
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    renderer = mujoco.Renderer(model, height=480, width=640) if render_video_path is not None else None

    q_curr = np.array([0.0, 0.45, 1.15, 0.0, 1.10, 0.0], dtype=np.float64)
    data.qpos[:] = q_curr
    mujoco.mj_forward(model, data)

    shoulder_origin = np.array([0.0, 0.0, 0.22], dtype=np.float64)
    q_low = model.jnt_range[:, 0]
    q_high = model.jnt_range[:, 1]
    q_half = 0.5 * (q_high - q_low)
    q_mid = 0.5 * (q_high + q_low)

    obstacles = [o for o in scene.objects if o.role == "obstacle"]
    human_zones = [o for o in scene.objects if o.role == "human_zone"]

    violations: list[SimViolation] = []
    seen_violation_keys: set[tuple[int, str]] = set()
    min_clearance_m = 999.0
    max_joint_util = 0.0
    total_time_s = 0.0
    waypoints_checked = 0
    frames: list[np.ndarray] = []

    def add_violation(line_no: int, op: str, kind: str, detail: str) -> None:
        key = (line_no, kind)
        if key not in seen_violation_keys:
            seen_violation_keys.add(key)
            violations.append(SimViolation(line_no=line_no, op=op, kind=kind, detail=detail))  # type: ignore[arg-type]

    prev_xyz = data.site_xpos[ee_site_id].copy()

    for step in program.steps:
        target_xyz = np.array(step.xyz, dtype=np.float64)
        # Check target reachability from shoulder
        dist_from_shoulder = float(np.linalg.norm(target_xyz - shoulder_origin))
        if dist_from_shoulder > scene.max_reach_m or float(np.hypot(target_xyz[0], target_xyz[1])) < scene.min_reach_m:
            add_violation(
                step.line_no,
                step.op,
                "OUT_OF_REACH",
                f"Target ({target_xyz[0]:.2f}, {target_xyz[1]:.2f}, {target_xyz[2]:.2f}) exceeds cobot reach ({scene.max_reach_m:.2f} m).",
            )

        # Interpolate smooth Cartesian motion between previous pose and target pose
        seg_dist = float(np.linalg.norm(target_xyz - prev_xyz))
        n_sub = 4 if step.op in ("GRASP", "RELEASE") else max(8, int(seg_dist / 0.035))
        vel_mps = 0.35 * (step.speed_pct / 100.0)
        total_time_s += 0.35 if step.op in ("GRASP", "RELEASE") else (seg_dist / max(vel_mps, 0.05))

        step_fail_msg = ""

        for s_i in range(1, n_sub + 1):
            alpha = s_i / float(n_sub)
            wp_xyz = (1.0 - alpha) * prev_xyz + alpha * target_xyz
            q_sol, ik_err = _solve_ik_step(model, data, ee_site_id, wp_xyz, q_curr)
            q_curr = q_sol
            waypoints_checked += 1

            # 1) IK / Reachability check
            if ik_err > 0.045:
                msg = f"L{step.line_no:02d} OUT_OF_REACH: IK error {ik_err*100:.1f} cm at target {step.target_name}"
                add_violation(step.line_no, step.op, "OUT_OF_REACH", msg)
                step_fail_msg = msg

            # 2) Joint limit utilization check
            util_vec = np.abs(q_curr - q_mid) / np.maximum(q_half, 1e-4) * 100.0
            cur_max_util = float(np.max(util_vec))
            max_joint_util = max(max_joint_util, cur_max_util)
            if cur_max_util >= 97.5:
                j_idx = int(np.argmax(util_vec))
                msg = f"L{step.line_no:02d} JOINT_LIMIT: joint A{j_idx+1} at {cur_max_util:.1f}% of physical range"
                add_violation(step.line_no, step.op, "JOINT_LIMIT", msg)
                step_fail_msg = msg

            # 3) Real MuJoCo geometric collision check (robot_* vs obs_* or table_top)
            for c_i in range(data.ncon):
                con = data.contact[c_i]
                g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                names = {g1, g2}
                has_robot = any(n.startswith("robot_") for n in names)
                obs_hit = [n for n in names if n.startswith("obs_")]
                if has_robot and obs_hit:
                    obs_name = obs_hit[0].replace("obs_", "")
                    msg = f"L{step.line_no:02d} COLLISION: robot link hit obstacle '{obs_name}'"
                    add_violation(step.line_no, step.op, "COLLISION", msg)
                    step_fail_msg = msg
                elif has_robot and "table_top" in names and wp_xyz[2] < 0.015:
                    msg = f"L{step.line_no:02d} COLLISION: gripper struck worktable surface"
                    add_violation(step.line_no, step.op, "COLLISION", msg)
                    step_fail_msg = msg

            # 4) Analytical clearance to obstacles & human keep-out zones
            ee_pos = data.site_xpos[ee_site_id].copy()
            for obs in obstacles:
                xy_d = math.hypot(ee_pos[0] - obs.x, ee_pos[1] - obs.y)
                z_gap = ee_pos[2] - (obs.z + obs.height * 0.5)
                if xy_d < (obs.radius + 0.03):
                    min_clearance_m = min(min_clearance_m, max(0.0, z_gap))
                    if z_gap < 0.015:
                        msg = f"L{step.line_no:02d} COLLISION: gripper clearance {z_gap*100:.1f} cm at '{obs.label}'"
                        add_violation(step.line_no, step.op, "COLLISION", msg)
                        step_fail_msg = msg
                else:
                    min_clearance_m = min(min_clearance_m, math.hypot(max(0.0, xy_d - obs.radius), max(0.0, z_gap)))

            for hz in human_zones:
                hz_d = math.hypot(ee_pos[0] - hz.x, ee_pos[1] - hz.y)
                if hz_d < hz.radius:
                    msg = f"L{step.line_no:02d} HUMAN_ZONE_INTRUSION: entered '{hz.label}' (dist={hz_d*100:.1f} cm)"
                    add_violation(step.line_no, step.op, "HUMAN_ZONE_INTRUSION", msg)
                    step_fail_msg = msg

            if renderer is not None:
                renderer.update_scene(data, camera="cell_cam")
                rgb = renderer.render()
                hud_rgb = _draw_sim_hud(
                    rgb,
                    step=step,
                    status_ok=(len(violations) == 0),
                    violation_msg=step_fail_msg,
                    clearance_cm=0.0 if min_clearance_m > 50 else min_clearance_m * 100.0,
                    joint_util=max_joint_util,
                )
                frames.append(hud_rgb)

        prev_xyz = target_xyz

    if renderer is not None:
        renderer.close()

    video_str = None
    if render_video_path is not None and frames:
        render_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(render_video_path, frames, fps=24)
        video_str = str(render_video_path)

    suggested_fix = None
    v_kinds = {v.kind for v in violations}
    if "COLLISION" in v_kinds:
        suggested_fix = "Raise safe transit height to 0.34 m (+15 cm clearance above obstacle) and re-verify."
    elif "HUMAN_ZONE_INTRUSION" in v_kinds:
        suggested_fix = "Reassign target outside Operator Loading Zone and re-verify."
    elif "OUT_OF_REACH" in v_kinds:
        suggested_fix = "Move target inside 0.72 m cobot reach envelope or reposition tray closer to base."

    return SimCheckResult(
        passed=(len(violations) == 0),
        violations=violations,
        min_obstacle_clearance_cm=round(0.0 if min_clearance_m > 50 else min_clearance_m * 100.0, 2),
        max_joint_util_pct=round(max_joint_util, 1),
        cycle_time_s=round(total_time_s, 2),
        waypoints_checked=waypoints_checked,
        video_path=video_str,
        suggested_fix=suggested_fix,
    )
