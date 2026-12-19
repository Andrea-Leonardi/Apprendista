"""Real 3D 6-DoF KUKA LBR iisy 3 R760 MuJoCo Simulator & Deterministic Program Verifier.

Uses the official Apache-2.0 KUKA LBR iisy 3 R760 CAD meshes & joint limits from
`kroshu/kuka_robot_descriptions` (referenced in the track library) + Zimmer parallel gripper.
Performs 100% offline deterministic verification:
  - Reachability (workspace envelope + 6-DoF Jacobian DLS IK residual)
  - Official KUKA A1..A6 joint limits
  - Real MuJoCo geometric collision detection (official collision STLs vs obstacles & bench)
  - Operator loading-zone intrusion check
  - Renders crisp 720p-like 3D MP4 replay with the picked object visibly carried by the gripper!
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from .schema import ProgramStep, RobotProgram, SimCheckResult, SimViolation, WorkspaceScene

MESH_DIR = Path(__file__).resolve().parent.parent / "models" / "kuka_lbr_iisy3_r760"


def build_kuka_cell_mjcf(scene: WorkspaceScene, pick_obj_id: str | None = None) -> str:
    """Build MuJoCo MJCF with official KUKA LBR iisy 3 R760 CAD meshes, Zimmer gripper, and dynamic scene."""
    vis_dir = (MESH_DIR / "visual").as_posix()
    col_dir = (MESH_DIR / "collision").as_posix()
    has_meshes = (MESH_DIR / "visual" / "base_link.stl").exists()

    # Scene objects (excluding the actively picked object which becomes a movable mocap body!)
    pick_obj = next((o for o in scene.objects if o.id == pick_obj_id), None)
    obj_geoms = []
    for o in scene.objects:
        if pick_obj is not None and o.id == pick_obj.id:
            continue
        r, g, b = o.color_rgb
        if o.role == "obstacle":
            obj_geoms.append(
                f'    <geom name="obs_{o.id}" type="cylinder" pos="{o.x:.3f} {o.y:.3f} {o.z:.3f}" '
                f'size="{o.radius:.3f} {o.height * 0.5:.3f}" rgba="{r:.2f} {g:.2f} {b:.2f} 1" '
                f'contype="1" conaffinity="1"/>'
            )
        elif o.role == "human_zone":
            obj_geoms.append(
                f'    <geom name="hzone_{o.id}" type="cylinder" pos="{o.x:.3f} {o.y:.3f} 0.004" '
                f'size="{o.radius:.3f} 0.004" rgba="{r:.2f} {g:.2f} {b:.2f} 0.45" '
                f'contype="0" conaffinity="0"/>'
            )
        elif o.role == "tray":
            obj_geoms.append(
                f'    <geom name="tray_{o.id}" type="box" pos="{o.x:.3f} {o.y:.3f} {o.z:.3f}" '
                f'size="{o.radius:.3f} {o.radius:.3f} {o.height * 0.5:.3f}" '
                f'rgba="{r:.2f} {g:.2f} {b:.2f} 0.92" contype="0" conaffinity="0"/>'
            )
        else:
            obj_geoms.append(
                f'    <geom name="part_{o.id}" type="cylinder" pos="{o.x:.3f} {o.y:.3f} {o.z:.3f}" '
                f'size="{o.radius * 0.65:.3f} {o.height * 0.5:.3f}" '
                f'rgba="{r:.2f} {g:.2f} {b:.2f} 1" contype="0" conaffinity="0"/>'
            )

    objects_xml = "\n".join(obj_geoms)

    # Movable mocap body for the carried part so the jury sees the cobot physically move it!
    if pick_obj is not None:
        pr, pg, pb = pick_obj.color_rgb
        carried_xml = (
            f'    <body name="carried_part" mocap="true" pos="{pick_obj.x:.3f} {pick_obj.y:.3f} {pick_obj.z:.3f}">\n'
            f'      <geom name="carried_geom" type="cylinder" size="{pick_obj.radius * 0.68:.3f} {pick_obj.height * 0.5:.3f}" '
            f'rgba="{pr:.2f} {pg:.2f} {pb:.2f} 1" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )
    else:
        carried_xml = (
            '    <body name="carried_part" mocap="true" pos="0.38 -0.20 0.05">\n'
            '      <geom name="carried_geom" type="cylinder" size="0.025 0.04" rgba="0.18 0.55 0.95 1" contype="0" conaffinity="0"/>\n'
            '    </body>'
        )

    if has_meshes:
        mesh_assets = f"""    <mesh name="vis_base" file="{vis_dir}/base_link.stl"/>
    <mesh name="vis_l1" file="{vis_dir}/link_1.stl"/>
    <mesh name="vis_l2" file="{vis_dir}/link_2.stl"/>
    <mesh name="vis_l3" file="{vis_dir}/link_3.stl"/>
    <mesh name="vis_l4" file="{vis_dir}/link_4.stl"/>
    <mesh name="vis_l5" file="{vis_dir}/link_5.stl"/>
    <mesh name="vis_l6" file="{vis_dir}/link_6.stl"/>
    <mesh name="col_l2" file="{col_dir}/link_2.stl"/>
    <mesh name="col_l3" file="{col_dir}/link_3.stl"/>
    <mesh name="col_l4" file="{col_dir}/link_4.stl"/>
    <mesh name="col_l5" file="{col_dir}/link_5.stl"/>
    <mesh name="col_l6" file="{col_dir}/link_6.stl"/>"""

        # Exact official URDF transforms & joint limits of KUKA LBR iisy 3 R760
        robot_xml = """    <body name="base_link" pos="0 0 0">
      <geom name="vis_base_g" type="mesh" mesh="vis_base" material="kuka_dark" contype="0" conaffinity="0"/>

      <body name="link_1" pos="0 0 0.1264">
        <joint name="A1" type="hinge" axis="0 0 -1" range="-3.2289 3.2289"/>
        <geom name="vis_l1_g" type="mesh" mesh="vis_l1" material="kuka_white" contype="0" conaffinity="0"/>

        <body name="link_2" pos="0 0 0.0886" euler="-1.5707963 0 0">
          <joint name="A2" type="hinge" axis="0 0 1" range="-4.0143 0.8727"/>
          <geom name="vis_l2_g" type="mesh" mesh="vis_l2" material="kuka_white" contype="0" conaffinity="0"/>
          <geom name="robot_col_l2" type="mesh" mesh="col_l2" rgba="1 0 0 0" contype="1" conaffinity="1"/>

          <body name="link_3" pos="0.3 0 0" euler="0 0 -1.5707963">
            <joint name="A3" type="hinge" axis="0 0 1" range="-2.6180 2.6180"/>
            <geom name="vis_l3_g" type="mesh" mesh="vis_l3" material="kuka_orange" contype="0" conaffinity="0"/>
            <geom name="robot_col_l3" type="mesh" mesh="col_l3" rgba="1 0 0 0" contype="1" conaffinity="1"/>

            <body name="link_4" pos="0 0 0" euler="1.5707963 0 0">
              <joint name="A4" type="hinge" axis="0 0 1" range="-3.0543 3.0543"/>
              <geom name="vis_l4_g" type="mesh" mesh="vis_l4" material="kuka_white" contype="0" conaffinity="0"/>
              <geom name="robot_col_l4" type="mesh" mesh="col_l4" rgba="1 0 0 0" contype="1" conaffinity="1"/>

              <body name="link_5" pos="0 0 -0.3" euler="-1.5707963 0 0">
                <joint name="A5" type="hinge" axis="0 0 1" range="-1.9199 1.9199"/>
                <geom name="vis_l5_g" type="mesh" mesh="vis_l5" material="kuka_white" contype="0" conaffinity="0"/>
                <geom name="robot_col_l5" type="mesh" mesh="col_l5" rgba="1 0 0 0" contype="1" conaffinity="1"/>

                <body name="link_6" pos="0 0 0" euler="1.5707963 0 0">
                  <joint name="A6" type="hinge" axis="0 0 1" range="-3.8397 3.8397"/>
                  <geom name="vis_l6_g" type="mesh" mesh="vis_l6" material="kuka_dark" contype="0" conaffinity="0"/>
                  <geom name="robot_col_l6" type="mesh" mesh="col_l6" rgba="1 0 0 0" contype="1" conaffinity="1"/>

                  <!-- Zimmer Parallel Gripper mounted at official flange (z = -0.1605) -->
                  <body name="zimmer_gripper" pos="0 0 -0.1605">
                    <geom name="robot_gripper_body" type="box" pos="0 0 -0.018" size="0.026 0.016 0.018"
                          material="kuka_dark" contype="1" conaffinity="1"/>
                    <geom name="robot_finger_l" type="box" pos="0.017 0 -0.048" size="0.004 0.008 0.018"
                          material="kuka_orange" contype="1" conaffinity="1"/>
                    <geom name="robot_finger_r" type="box" pos="-0.017 0 -0.048" size="0.004 0.008 0.018"
                          material="kuka_orange" contype="1" conaffinity="1"/>
                    <site name="ee_site" pos="0 0 -0.062" size="0.008" rgba="0.1 0.9 0.9 0.9"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""
    else:
        mesh_assets = ""
        robot_xml = """    <body name="base_link" pos="0 0 0">
      <geom name="robot_pedestal" type="cylinder" pos="0 0 0.07" size="0.075 0.07" material="kuka_dark" contype="0" conaffinity="0"/>
      <body name="link_1" pos="0 0 0.14">
        <joint name="A1" type="hinge" axis="0 0 1" range="-3.22 3.22"/>
        <body name="link_2" pos="0 0 0.08">
          <joint name="A2" type="hinge" axis="0 1 0" range="-2.44 2.44"/>
          <geom name="robot_upper_arm" type="capsule" fromto="0 0 0 0 0 0.34" size="0.04" material="kuka_white" contype="1" conaffinity="1"/>
          <body name="link_3" pos="0 0 0.34">
            <joint name="A3" type="hinge" axis="0 1 0" range="-2.61 2.61"/>
            <geom name="robot_forearm" type="capsule" fromto="0 0 0 0 0 0.32" size="0.032" material="kuka_orange" contype="1" conaffinity="1"/>
            <body name="link_4" pos="0 0 0.32">
              <joint name="A4" type="hinge" axis="0 0 1" range="-3.05 3.05"/>
              <body name="link_5" pos="0 0 0.045">
                <joint name="A5" type="hinge" axis="0 1 0" range="-1.92 1.92"/>
                <body name="link_6" pos="0 0 0.065">
                  <joint name="A6" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                  <geom name="robot_gripper_body" type="box" pos="0 0 0.022" size="0.026 0.016 0.018" material="kuka_dark" contype="1" conaffinity="1"/>
                  <site name="ee_site" pos="0 0 0.062" size="0.008" rgba="0.1 0.9 0.9 0.9"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>"""

    return f"""<mujoco model="kuka_lbr_iisy3_r760_cell">
  <compiler angle="radian" eulerseq="xyz"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <visual>
    <global offwidth="720" offheight="512"/>
    <headlight diffuse="0.72 0.72 0.76" ambient="0.38 0.38 0.42" specular="0.30 0.30 0.30"/>
    <rgba haze="0.92 0.94 0.97 1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.80 0.84 0.90" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.93 0.94 0.96" rgb2="0.86 0.88 0.91"/>
    <material name="bench_mat" texture="grid" texrepeat="10 10" reflectance="0.08"/>
    <material name="kuka_white" rgba="0.95 0.96 0.97 1" specular="0.35" shininess="0.4"/>
    <material name="kuka_orange" rgba="1.00 0.38 0.04 1" specular="0.4" shininess="0.5"/>
    <material name="kuka_dark" rgba="0.16 0.18 0.22 1" specular="0.3" shininess="0.4"/>
{mesh_assets}
  </asset>

  <worldbody>
    <light pos="0.9 -0.9 1.8" dir="-0.3 0.4 -1" diffuse="0.85 0.85 0.85"/>
    <light pos="-0.6 0.8 1.5" dir="0.3 -0.4 -1" diffuse="0.45 0.45 0.50"/>
    <camera name="cell_cam" pos="1.32 -0.92 0.92" xyaxes="0.57 0.82 0 -0.40 0.28 0.87"/>

    <!-- Workcell Tabletop -->
    <geom name="table_top" type="box" pos="0.34 0 -0.025" size="0.65 0.55 0.025"
          material="bench_mat" contype="1" conaffinity="1"/>

    <!-- Static Scene Objects -->
{objects_xml}

    <!-- Movable Picked Part -->
{carried_xml}

    <!-- Official KUKA LBR iisy 3 R760 Cobot -->
{robot_xml}
  </worldbody>
</mujoco>
"""


def _solve_ik_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ee_site_id: int,
    target_xyz: np.ndarray,
    q_init: np.ndarray,
    max_iters: int = 50,
) -> tuple[np.ndarray, float]:
    """Damped Least-Squares 6-DoF IK on official KUKA LBR iisy kinematics with downward-tool orientation bias."""
    q = q_init.copy()
    q_low = model.jnt_range[:, 0]
    q_high = model.jnt_range[:, 1]
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)

    # Neutral comfortable elbow-up pose for KUKA LBR iisy 3 R760 (all joints well inside limits!)
    q_pref_base = np.array([0.0, -1.60, 1.35, 0.0, 0.85, 0.0], dtype=np.float64)

    for _ in range(max_iters):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        ee_pos = data.site_xpos[ee_site_id].copy()
        pos_err = target_xyz - ee_pos

        # Keep Zimmer gripper pointing gently downward (-Z world aligns with -Z of link_6)
        site_mat = data.site_xmat[ee_site_id].reshape(3, 3)
        tool_z_world = -site_mat[:, 2]
        desired_down = np.array([0.0, 0.0, -1.0])
        rot_err = np.cross(tool_z_world, desired_down)

        pos_dist = float(np.linalg.norm(pos_err))
        if pos_dist < 0.003 and float(np.linalg.norm(rot_err)) < 0.12:
            break

        mujoco.mj_jacSite(model, data, jacp, jacr, ee_site_id)
        J = np.vstack([jacp, 0.06 * jacr])
        e = np.concatenate([pos_err, 0.06 * rot_err])
        jjt = J @ J.T + (0.04**2) * np.eye(6)
        dq = J.T @ np.linalg.solve(jjt, e)

        q_pref = q_pref_base.copy()
        q_pref[0] = -math.atan2(target_xyz[1], max(target_xyz[0], 0.05))
        # Nullspace projection so posture regularization never fights target reaching
        J_pinv = J.T @ np.linalg.solve(jjt, np.eye(6))
        null_proj = np.eye(6) - J_pinv @ J
        dq += 0.15 * (null_proj @ (q_pref - q))
        q = np.clip(q + 0.65 * dq, q_low * 0.96, q_high * 0.96)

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
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (16, 20, 26), -1)
    bgr = cv2.addWeighted(overlay, 0.86, bgr, 0.14, 0)

    badge_color = (60, 220, 100) if status_ok else (45, 55, 245)
    badge_text = "KUKA LBR iisy · PASS" if status_ok else "KUKA LBR iisy · FAIL"
    cv2.putText(bgr, badge_text, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, badge_color, 2, cv2.LINE_AA)
    cv2.putText(
        bgr,
        f"L{step.line_no:02d} {step.op} -> {step.target_name} ({step.speed_pct}%)",
        (275, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    bottom_line = (
        violation_msg[:84]
        if violation_msg
        else f"Clearance: {clearance_cm:.1f} cm | Max joint util: {joint_util:.0f}% | Gripper: {step.gripper}"
    )
    cv2.putText(
        bgr,
        bottom_line,
        (14, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        badge_color if violation_msg else (200, 210, 220),
        1,
        cv2.LINE_AA,
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def verify_program_in_mujoco(
    program: RobotProgram,
    scene: WorkspaceScene,
    render_video_path: Path | None = None,
) -> SimCheckResult:
    """Deterministically verify every line of a RobotProgram on the real KUKA LBR iisy 3 R760 model."""
    mjcf = build_kuka_cell_mjcf(scene, pick_obj_id=program.pick_object)
    model = mujoco.MjModel.from_xml_string(mjcf)
    data = mujoco.MjData(model)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    renderer = mujoco.Renderer(model, height=512, width=720) if render_video_path is not None else None

    q_curr = np.array([0.0, -1.60, 1.35, 0.0, 0.85, 0.0], dtype=np.float64)
    data.qpos[:] = q_curr
    mujoco.mj_forward(model, data)

    # Initial position of carried part on table
    pick_obj = next((o for o in scene.objects if o.id == program.pick_object), None)
    part_pos = (
        np.array([pick_obj.x, pick_obj.y, pick_obj.z], dtype=np.float64)
        if pick_obj is not None
        else np.array([0.38, -0.20, 0.05], dtype=np.float64)
    )
    if model.nmocap > 0:
        data.mocap_pos[0] = part_pos

    shoulder_origin = np.array([0.0, 0.0, 0.215], dtype=np.float64)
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
    carrying = False

    def add_violation(line_no: int, op: str, kind: str, detail: str) -> None:
        key = (line_no, kind)
        if key not in seen_violation_keys:
            seen_violation_keys.add(key)
            violations.append(SimViolation(line_no=line_no, op=op, kind=kind, detail=detail))  # type: ignore[arg-type]

    prev_xyz = data.site_xpos[ee_site_id].copy()

    for step in program.steps:
        target_xyz = np.array(step.xyz, dtype=np.float64)
        if step.op == "GRASP":
            carrying = True
        elif step.op == "RELEASE":
            carrying = False

        dist_from_shoulder = float(np.linalg.norm(target_xyz - shoulder_origin))
        if dist_from_shoulder > scene.max_reach_m or float(np.hypot(target_xyz[0], target_xyz[1])) < scene.min_reach_m:
            add_violation(
                step.line_no,
                step.op,
                "OUT_OF_REACH",
                f"Target ({target_xyz[0]:.2f}, {target_xyz[1]:.2f}, {target_xyz[2]:.2f}) exceeds cobot reach ({scene.max_reach_m:.2f} m).",
            )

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

            ee_pos = data.site_xpos[ee_site_id].copy()
            if carrying and model.nmocap > 0:
                part_pos = ee_pos + np.array([0.0, 0.0, -0.025])
                data.mocap_pos[0] = part_pos
                mujoco.mj_forward(model, data)

            # 1) Reachability / IK error
            if ik_err > 0.045:
                msg = f"L{step.line_no:02d} OUT_OF_REACH: IK error {ik_err*100:.1f} cm at target {step.target_name}"
                add_violation(step.line_no, step.op, "OUT_OF_REACH", msg)
                step_fail_msg = msg

            # 2) Official KUKA joint limits A1..A6
            util_vec = np.abs(q_curr - q_mid) / np.maximum(q_half, 1e-4) * 100.0
            cur_max_util = float(np.max(util_vec))
            max_joint_util = max(max_joint_util, cur_max_util)
            if cur_max_util >= 97.5:
                j_idx = int(np.argmax(util_vec))
                msg = f"L{step.line_no:02d} JOINT_LIMIT: KUKA joint A{j_idx+1} at {cur_max_util:.1f}% of physical range"
                add_violation(step.line_no, step.op, "JOINT_LIMIT", msg)
                step_fail_msg = msg

            # 3) Real MuJoCo geometric collision check (official collision STLs vs obstacles/table)
            for c_i in range(data.ncon):
                con = data.contact[c_i]
                g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                names = {g1, g2}
                has_robot = any(n.startswith("robot_") for n in names)
                obs_hit = [n for n in names if n.startswith("obs_")]
                if has_robot and obs_hit:
                    obs_name = obs_hit[0].replace("obs_", "")
                    msg = f"L{step.line_no:02d} COLLISION: KUKA arm hit obstacle '{obs_name}'"
                    add_violation(step.line_no, step.op, "COLLISION", msg)
                    step_fail_msg = msg
                elif has_robot and "table_top" in names and wp_xyz[2] < 0.015:
                    msg = f"L{step.line_no:02d} COLLISION: gripper struck worktable surface"
                    add_violation(step.line_no, step.op, "COLLISION", msg)
                    step_fail_msg = msg

            # 4) Analytical clearance to obstacles & human keep-out zones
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
        suggested_fix = "Move target inside 0.72 m KUKA LBR iisy reach envelope."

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
