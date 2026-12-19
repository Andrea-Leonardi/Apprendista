"""Apprendista — Interactive Demo App for Hack the Future (htf-track-7: Learning from a person).

Run:
    conda activate physical_ai
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import pandas as pd
import streamlit as st

from check_set import get_12_check_cases, run_check_set
from src.compiler import compile_demonstration, default_sme_scene
from src.prompt_vision import parse_prompt_for_objects, record_real_object_demo
from src.schema import DemoTrajectory, WorkspaceScene
from src.sim_verifier import verify_program_in_mujoco
from src.webcam_capture import process_video_file_demo, record_webcam_demo

st.set_page_config(page_title="Apprendista — Learning from a Person", layout="wide")

st.markdown(
    """
    <style>
      .pass-box {padding: 14px 18px; border-radius: 8px; background: #e8f8ee; border-left: 6px solid #16a34a; color: #14532d; font-weight: 600;}
      .fail-box {padding: 14px 18px; border-radius: 8px; background: #fef2f2; border-left: 6px solid #dc2626; color: #7f1d1d; font-weight: 600;}
      .ask-box  {padding: 14px 18px; border-radius: 8px; background: #fffbeb; border-left: 6px solid #d97706; color: #78350f;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Apprendista — From a Shown Job to a Checked Cobot Program")
st.caption(
    "Track 7: Learning from a person | Prompt + Real Object Tracking (YOLO11) or Hand Tracking (MediaPipe) -> "
    "Calibrated Ask-Back -> Readable Primitives & KUKA KRL -> Official KUKA LBR iisy 3 R760 MuJoCo Verification"
)

default_scene = default_sme_scene()
cases = get_12_check_cases()
preset_map: dict[str, DemoTrajectory] = {f"[{c.category}] {c.case_id}: {c.demo.title}": c.demo for c in cases}

if "active_scene" not in st.session_state:
    st.session_state.active_scene = default_scene
if "active_demo" not in st.session_state:
    st.session_state.active_demo = cases[5].demo
if "answers" not in st.session_state:
    st.session_state.answers = {}
if "last_sim" not in st.session_state:
    st.session_state.last_sim = None
if "detected_summary" not in st.session_state:
    st.session_state.detected_summary = []


ADB_EXE = Path(r"C:\Users\leoan\physical-ai-hackathon\adb_tools\platform-tools\adb.exe")


def _ensure_adb_tunnel() -> tuple[bool, str]:
    if not ADB_EXE.exists():
        return False, "adb.exe not found"
    try:
        subprocess.run([str(ADB_EXE), "start-server"], capture_output=True, text=True, timeout=6)
        res = subprocess.run(
            [str(ADB_EXE), "forward", "tcp:8080", "tcp:8080"],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if res.returncode == 0:
            return True, "USB tunnel active on 127.0.0.1:8080"
        return False, (res.stderr or res.stdout or "adb forward failed").strip()
    except Exception as exc:
        return False, str(exc)


def _normalize_cam_source(raw_str: str) -> int | str:
    raw = raw_str.strip()
    if raw.isdigit():
        return int(raw)
    if not raw.startswith(("http://", "https://", "rtsp://")):
        raw = "http://" + raw
    if raw.startswith("http") and raw.count("/") == 2:
        raw = raw + "/video"
    if "127.0.0.1:8080" in raw or "localhost:8080" in raw:
        _ensure_adb_tunnel()
    return raw


tab_demo, tab_checkset, tab_arch = st.tabs(
    ["1. Live Pipeline Demo", "2. 12-Case Check Set", "3. Real vs Mocked (Transparency)"]
)

with tab_demo:
    col_in, col_ask, col_code = st.columns([1.10, 1.10, 1.25], gap="medium")

    # --- STEP 1: SHOW THE JOB ---
    with col_in:
        st.subheader("Step 1 · Show the Job")
        input_mode = st.radio(
            "Demonstration mode",
            [
                "Prompt + Real Objects (YOLO11 -> 3D KUKA)",
                "Preset SME Demos",
                "Live Hand Tracking (AR Bench)",
                "Phone Video Upload (MP4/MOV)",
            ],
            horizontal=False,
        )

        if input_mode == "Prompt + Real Objects (YOLO11 -> 3D KUKA)":
            prompt_txt = st.text_input(
                "Spoken / Text Prompt (EN or IT)",
                value="pick up the cup and move it on the red book",
                key="yolo_prompt",
            )
            parsed = parse_prompt_for_objects(prompt_txt)
            st.caption(
                f"Parser (`{parsed.parser_source}`): **PICK**=`{parsed.pick_class}` · "
                f"**DEST**=`{parsed.place_class or 'moved end'}` · **AVOID**=`{parsed.avoid_classes or ['auto']}`"
            )
            cam_yolo = st.text_input(
                "Camera index or Tablet IP URL",
                value="http://127.0.0.1:8080/video",
                key="yolo_cam",
                help="http://127.0.0.1:8080/video (USB ADB tunnel) | 0 = laptop webcam | or http://<IP>:8080/video",
            )
            c1, c2 = st.columns(2)
            y_flip = c1.checkbox("Flip Horizontal", value=True, key="y_flip")
            y_rot = c2.checkbox("Rotate 180°", value=False, key="y_rot")

            if st.button("Detect Objects & Track Movement (YOLO11)", type="primary", width="stretch"):
                yolo_mp4 = Path(__file__).parent / "outputs" / "yolo_real_objects.mp4"
                try:
                    with st.spinner(
                        f"YOLO11 tracking '{parsed.pick_class}' on GPU — move the object on the desk, then press SPACE or 'q'..."
                    ):
                        y_demo, y_scene, _, y_vid, det_list = record_real_object_demo(
                            prompt=prompt_txt,
                            camera_source=_normalize_cam_source(cam_yolo),
                            flip_horizontal=y_flip,
                            rotate_180=y_rot,
                            annotated_out_path=yolo_mp4,
                        )
                    st.session_state.active_demo = y_demo
                    st.session_state.active_scene = y_scene
                    st.session_state.yolo_video = y_vid
                    st.session_state.detected_summary = det_list
                    st.session_state.answers = {}
                    st.session_state.last_sim = None
                    st.success(f"Tracked {len(y_demo.waypoints)} frames of '{parsed.pick_class}' and built 3D KUKA cell!")
                except Exception as exc:
                    st.error(f"YOLO11 tracking failed: {exc}")

            if st.session_state.get("detected_summary"):
                st.markdown("**Detected Real Objects Mapped to 3D Cell:**")
                for line in st.session_state["detected_summary"]:
                    st.write(f"- {line}")
            if st.session_state.get("yolo_video") and Path(st.session_state["yolo_video"]).exists():
                st.video(st.session_state["yolo_video"])

        elif input_mode == "Preset SME Demos":
            selected_label = st.selectbox("Pick a shop-floor scenario", list(preset_map.keys()), index=5)
            chosen_demo = preset_map[selected_label]
            custom_instr = st.text_input("Optional operator speech / note", value=chosen_demo.instruction)
            active_demo = chosen_demo.model_copy(update={"instruction": custom_instr})
            if (
                st.session_state.active_demo.demo_id != active_demo.demo_id
                or st.session_state.active_demo.instruction != active_demo.instruction
            ):
                st.session_state.active_demo = active_demo
                st.session_state.active_scene = default_scene
                st.session_state.detected_summary = []
                st.session_state.answers = {}
                st.session_state.last_sim = None

        elif input_mode == "Phone Video Upload (MP4/MOV)":
            up_instr = st.text_input("Optional spoken/text hint", value="Move part to the left tray", key="up_instr")
            uploaded = st.file_uploader("Upload 5–10s phone video of your hand over the desk", type=["mp4", "mov", "avi", "webm"])
            if uploaded is not None and st.button("Extract Hand Trajectory (MediaPipe 21-pt)", type="primary", width="stretch"):
                tmp_in = Path(__file__).parent / "outputs" / f"upload_{uploaded.name}"
                tmp_in.parent.mkdir(parents=True, exist_ok=True)
                tmp_in.write_bytes(uploaded.getvalue())
                tracked_mp4 = Path(__file__).parent / "outputs" / "tracked_phone_demo.mp4"
                try:
                    with st.spinner("Tracking 21-point hand skeleton across phone video..."):
                        vid_demo, tracked_path = process_video_file_demo(
                            tmp_in, instruction=up_instr, scene=default_scene, annotated_out_path=tracked_mp4
                        )
                    st.session_state.active_demo = vid_demo
                    st.session_state.active_scene = default_scene
                    st.session_state.tracked_video = tracked_path
                    st.session_state.answers = {}
                    st.session_state.last_sim = None
                    st.success(f"Extracted {len(vid_demo.waypoints)} hand waypoints from phone video!")
                except Exception as exc:
                    st.error(f"Video tracking failed: {exc}")
            if st.session_state.get("tracked_video") and Path(st.session_state["tracked_video"]).exists():
                st.video(st.session_state["tracked_video"])

        else:
            cam_src_raw = st.text_input(
                "Camera index or Phone IP stream URL",
                value="http://127.0.0.1:8080/video",
                help="http://127.0.0.1:8080/video (USB ADB tunnel) | 0 = laptop webcam | or http://<IP>:8080/video",
            )
            cam_instr = st.text_input("Optional spoken/text hint", value="Move part to the left tray", key="cam_instr")
            c_flip, c_rot = st.columns(2)
            flip_h = c_flip.checkbox("Flip Horizontal (un-mirror)", value=True)
            rot_180 = c_rot.checkbox("Rotate 180°", value=False)
            if st.button("Start Continuous Hand Tracking (SPACE / 'q' to stop)", type="primary", width="stretch"):
                live_mp4 = Path(__file__).parent / "outputs" / "live_hand_recording.mp4"
                try:
                    with st.spinner("Live hand tracking — pinch to PICK, lift, open to PLACE, press SPACE or 'q' when done..."):
                        live_demo, live_path = record_webcam_demo(
                            duration_s=None,
                            instruction=cam_instr,
                            camera_source=_normalize_cam_source(cam_src_raw),
                            scene=default_scene,
                            flip_horizontal=flip_h,
                            rotate_180=rot_180,
                            annotated_out_path=live_mp4,
                        )
                    st.session_state.active_demo = live_demo
                    st.session_state.active_scene = default_scene
                    st.session_state.live_video = live_path
                    st.session_state.answers = {}
                    st.session_state.last_sim = None
                    st.success(f"Captured {len(live_demo.waypoints)} hand waypoints! Compiled to primitives on the right.")
                except Exception as exc:
                    st.error(f"Camera capture failed: {exc}")
            if st.session_state.get("live_video") and Path(st.session_state["live_video"]).exists():
                st.video(st.session_state["live_video"])

        scene: WorkspaceScene = st.session_state.active_scene
        demo: DemoTrajectory = st.session_state.active_demo
        st.info(
            f"**Active demo:** {demo.title}\n\n"
            f"**Scene:** {scene.name}\n\n"
            f"**Waypoints:** {len(demo.waypoints)} · **Source:** `{demo.source}`"
        )

        with st.expander("3D Cell Objects (KUKA LBR iisy 3 R760)", expanded=False):
            bench_rows = [
                {"ID": o.id, "Label": o.label, "Role": o.role, "X (m)": o.x, "Y (m)": o.y, "Z (m)": o.z}
                for o in scene.objects
            ]
            st.dataframe(pd.DataFrame(bench_rows), hide_index=True, width="stretch")

    # --- STEP 2: AMBIGUITY GATE (ASK-BACK) ---
    comp = compile_demonstration(demo, scene, answers=st.session_state.answers)

    with col_ask:
        st.subheader("Step 2 · Ambiguity Gate (Ask-Back)")
        if comp.ambiguities:
            st.markdown(
                f'<div class="ask-box"><b>Execution paused:</b> {len(comp.ambiguities)} ambiguity item(s) below '
                f'confidence threshold (τ = 0.75). Operator confirmation required before robot moves.</div>',
                unsafe_allow_html=True,
            )
            st.write("")
            pending_choices: dict[str, str] = {}
            for amb in comp.ambiguities:
                st.markdown(f"**{amb.kind}** — confidence `{amb.confidence:.2f}` < `{amb.threshold:.2f}`")
                st.write(amb.question)
                if amb.candidates_debug:
                    st.progress(min(1.0, max(0.0, amb.confidence)), text=f"Top-1 confidence: {int(amb.confidence*100)}%")
                choice_label = st.radio(
                    f"Resolve {amb.id}",
                    amb.options,
                    key=f"radio_{demo.demo_id}_{amb.id}",
                    label_visibility="collapsed",
                )
                idx = amb.options.index(choice_label)
                pending_choices[amb.id] = amb.option_values[idx]
                st.divider()

            if st.button("Confirm Answers & Compile Program", type="primary", width="stretch"):
                st.session_state.answers.update(pending_choices)
                st.session_state.last_sim = None
                st.rerun()
        else:
            st.markdown(
                '<div class="pass-box">Intent clear (0 unresolved ambiguities) — Ready for KUKA LBR iisy Verification.</div>',
                unsafe_allow_html=True,
            )
            if st.session_state.answers:
                st.write("Operator clarifications recorded:")
                st.json(st.session_state.answers)
                if st.button("Reset Clarifications", width="stretch"):
                    st.session_state.answers = {}
                    st.session_state.last_sim = None
                    st.rerun()

    # --- STEP 3: READABLE PROGRAM & KUKA KRL ---
    with col_code:
        st.subheader("Step 3 · Readable Program & KRL")
        if comp.program is not None:
            t_read, t_krl = st.tabs(["Human-Readable Primitives", "KUKA KRL (.src)"])
            with t_read:
                st.code(comp.program.to_readable_text(), language="bash")
            with t_krl:
                krl_text = comp.program.to_kuka_krl()
                st.code(krl_text, language="pascal")
                st.download_button(
                    "Download KUKA .src",
                    data=krl_text,
                    file_name=f"{comp.program.program_name}.src",
                    mime="text/plain",
                    width="stretch",
                )

    st.divider()

    # --- STEP 4: OFFICIAL KUKA LBR iisy 3 R760 MUJOCO VERIFICATION ---
    st.subheader("Step 4 · Deterministic MuJoCo 6-DoF Verification (Official KUKA LBR iisy 3 R760)")

    col_btn1, col_btn2, col_btn3 = st.columns([1.2, 1.2, 1.6])
    can_run = comp.program is not None and len(comp.ambiguities) == 0
    with col_btn1:
        run_sim_clicked = st.button(
            "Verify on KUKA LBR iisy (MuJoCo 3D)",
            type="primary",
            disabled=not can_run,
            width="stretch",
        )
    with col_btn2:
        force_sim_clicked = st.button(
            "Simulate Anyway (Preview Risk)",
            disabled=comp.program is None or can_run,
            width="stretch",
        )
    with col_btn3:
        if st.session_state.last_sim is not None and not st.session_state.last_sim.passed:
            if st.button("Auto-Fix Safe Clearance (+15 cm) & Re-Verify", width="stretch"):
                st.session_state.answers["clearance_mode"] = "auto_lift"
                comp_fixed = compile_demonstration(demo, scene, answers=st.session_state.answers)
                out_mp4 = Path(__file__).parent / "outputs" / "sim_replay.mp4"
                with st.spinner("Re-verifying fixed program on KUKA LBR iisy 3 R760..."):
                    st.session_state.last_sim = verify_program_in_mujoco(comp_fixed.program, scene, render_video_path=out_mp4)
                st.rerun()

    if (run_sim_clicked or force_sim_clicked) and comp.program is not None:
        out_mp4 = Path(__file__).parent / "outputs" / "sim_replay.mp4"
        with st.spinner("Running 6-DoF KUKA LBR iisy IK, joint-limit checks & CAD collision detection in MuJoCo..."):
            st.session_state.last_sim = verify_program_in_mujoco(comp.program, scene, render_video_path=out_mp4)

    sim_res = st.session_state.last_sim
    if sim_res is not None:
        c_vid, c_metrics = st.columns([1.3, 1.0], gap="large")
        with c_vid:
            if sim_res.video_path and Path(sim_res.video_path).exists():
                st.video(sim_res.video_path)
        with c_metrics:
            if sim_res.passed:
                st.markdown(
                    '<div class="pass-box">VERIFICATION PASSED — Safe to export to KUKA LBR iisy controller.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="fail-box">VERIFICATION FAILED — {len(sim_res.violations)} violation(s) caught before real arm moved.</div>',
                    unsafe_allow_html=True,
                )
            st.write("")
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Min Clearance",
                "Clear (no obs)" if sim_res.min_obstacle_clearance_cm >= 99.0 else f"{sim_res.min_obstacle_clearance_cm:.1f} cm",
            )
            m2.metric("Max Joint Util", f"{sim_res.max_joint_util_pct:.0f}%")
            m3.metric("Est. Cycle Time", f"{sim_res.cycle_time_s:.1f} s")

            if sim_res.violations:
                st.markdown("**Caught Violations:**")
                for v in sim_res.violations:
                    st.error(f"**Line {v.line_no:02d} (`{v.op}`)** · `{v.kind}` — {v.detail}")
                if sim_res.suggested_fix:
                    st.warning(f"**Suggested fix:** {sim_res.suggested_fix}")
            else:
                st.success(f"Checked {sim_res.waypoints_checked} interpolated KUKA 6-DoF configurations with zero collisions.")

with tab_checkset:
    st.subheader("Honest 12-Case Deterministic Check Set (Official KUKA LBR iisy 3 R760)")
    st.write(
        "Evaluates 4 CLEAR demos (expect 0 ambiguities + SIM PASS), 4 AMBIGUOUS demos (expect Ask-Back triggered), "
        "and 4 UNSAFE demos (expect MuJoCo SIM FAIL on collision, reach, or human-zone intrusion)."
    )
    if st.button("Run All 12 Cases Live on KUKA LBR iisy", type="primary"):
        with st.spinner("Running 12 cases through compiler + official KUKA LBR iisy MuJoCo verifier..."):
            passed, total, rows = run_check_set()
        k1, k2, k3 = st.columns(3)
        k1.metric("Overall Check-Set Score", f"{passed} / {total}", f"{passed / total * 100:.1f}%")
        k2.metric("Kill Criterion Threshold", ">= 75% (9/12)", "PASS" if passed / total >= 0.75 else "FAIL")
        k3.metric("External API Dependency", "0%", "100% offline local")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

with tab_arch:
    st.subheader("Real vs Mocked Declaration (Hackathon Transparency)")
    st.table(
        pd.DataFrame(
            [
                {"Component": "Prompt -> Target/Obstacle Parser (LLM + Offline NLP)", "Status": "REAL (runs locally)", "Notes": "Uses OpenAI/LM Studio if configured in .env; deterministic bilingual IT/EN fallback offline"},
                {"Component": "Real Object Detection & Movement Tracking (YOLO11)", "Status": "REAL (GPU RTX 4070)", "Notes": "Detects real tabletop objects (bottle, cup, cell phone, mouse, book...) and tracks displacement"},
                {"Component": "Hand Tracking (Google MediaPipe 21-pt HandLandmarker)", "Status": "REAL (offline CPU)", "Notes": "Live stream + uploaded MP4/MOV video support"},
                {"Component": "Ambiguity Gate (softmax confidence + threshold τ=0.75)", "Status": "REAL (deterministic)", "Notes": "Inspired by KnowNo (arXiv:2307.01928)"},
                {"Component": "Readable Program + KUKA KRL (.src) export", "Status": "REAL (generated per run)", "Notes": "Matches KUKA LBR iisy / Zimmer gripper conventions"},
                {"Component": "6-DoF KUKA LBR iisy 3 R760 Physics & Collision Check (MuJoCo)", "Status": "REAL (official Apache-2.0 CAD STLs)", "Notes": "From kroshu/kuka_robot_descriptions; official joint limits & collision STLs"},
                {"Component": "3D depth sensor (RGB-D camera) & physical KRC5 execution", "Status": "SIMULATED TODAY", "Notes": "No RGB-D camera on site -> mapped into 3D simulated cell; production swaps in 1x ~€300 RGB-D camera"},
            ]
        )
    )
