# Apprendista — From a Shown Job to a Checked Cobot Program

Track: **Learning from a person** (`htf-track-7`) — *Hack the Future · Robotics & Physical AI (OGR Torino, 19/12/2026)* `[verified: Control8]`

## What it does
1. **Show (Prompt + Real Objects or Live Hand Demo):** parses EN/IT operator intent (optional LLM + offline NLP fallback), tracks real tabletop objects on GPU via **YOLO11** + **OpenCV HSV color fallback** and 21-point hand skeleton via **MediaPipe 1.5 HandLandmarker**, with fused displacement+hand grasp detection.
2. **Ambiguity Gate (Ask-Back):** computes calibrated softmax candidate confidences (`τ = 0.75`, inspired by KnowNo) and pauses to ask targeted shop-floor questions whenever pick/place target, relative perspective (`left`/`right`), obstacle avoidance strategy, fragile grip speed, release stabilization, or batch cycle mode is unclear.
3. **Human-Readable Program + KUKA KRL Export:** compiles the clarified demonstration into dynamic variable-length typed primitives (`HOME`, `APPROACH`, `MOVE_DOWN`, `GRASP`, `VERIFY_GRIP`, `LIFT`, `MOVE_SAFE`/`MOVE_VIA`, `PLACE`, `WAIT`, `RELEASE`, `LOOP_BATCH`) and exports downloadable **KUKA KRL (`.src`)** for LBR iisy + Zimmer gripper.
4. **Deterministic MuJoCo 6-DoF Verification:** builds a dynamic 3D cell with procedural 3D assets (17+ object types) and official Apache-2.0 **KUKA LBR iisy 3 R760** CAD meshes (`kroshu/kuka_robot_descriptions`), running 6-DoF Damped Least-Squares Jacobian IK, `A1..A6` joint-limit checks, CAD collision detection, and human-zone checks (`PASS/FAIL`) with 3D MP4 replay — 100% offline.

## Quickstart (Conda `physical_ai`)

```powershell
conda activate physical_ai
python check_set.py        # runs 12-case deterministic benchmark (CLEAR / AMBIGUOUS / UNSAFE)
streamlit run app.py       # launches live interactive demo UI
```

See [HACK.md](HACK.md) for the live 8hack canvas, SPOF table, and verification log.
