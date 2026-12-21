<div align="center">

# Apprendista

### *Show the job. Read the program. See it checked. Then the robot moves.*

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo 6-DoF](https://img.shields.io/badge/MuJoCo-6--DoF%20CAD%20Sim-FF6F00)](https://mujoco.org/)
[![YOLO11 + MediaPipe](https://img.shields.io/badge/Vision-YOLO11%20%2B%20MediaPipe%201.5-00A86B)](https://docs.ultralytics.com/)
[![KUKA LBR iisy](https://img.shields.io/badge/Robot-KUKA%20LBR%20iisy%203%20R760-FF5800)](https://github.com/kroshu/kuka_robot_descriptions)
[![Check Set 12/12](https://img.shields.io/badge/Deterministic%20Check%20Set-12%2F12%20(100%25)-16A34A)](#12-case-deterministic-check-set)

**From a 15-second offline demonstration to a human-readable, ambiguity-checked, simulation-verified KUKA cobot program.**  
Built at **Hack the Future · Robotics & Physical AI** (*Kakashi Venture Accelerator × OGR Torino* — Track: *Learning from a Person*).

</div>

---

## Live Demo: Real Table → Verified KUKA LBR iisy 3 R760

> **Prompt:** `"pick up the cup and move it on the red book"`  
> The operator moves a real cup over a water bottle onto a red book in front of a camera. **Apprendista** tracks the hand and tabletop objects live, asks targeted clarifying questions, compiles readable primitives + **KUKA KRL (`.src`)**, reconstructs the 3D scene, and verifies every joint configuration on the official **KUKA LBR iisy 3 R760** CAD model before the real arm moves.

<table>
  <tr>
    <th width="50%">Step 1 · Live Camera Demonstration (YOLO11 + MediaPipe + HSV)</th>
    <th width="50%">Step 4 · Verified 3D Execution (Official KUKA LBR iisy CAD)</th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/demo_step1_vision.gif" alt="Live YOLO11 and MediaPipe hand tracking of real cup over bottle onto red book" width="100%"/>
    </td>
    <td align="center">
      <img src="assets/demo_kuka_pass.gif" alt="Official KUKA LBR iisy 3 R760 MuJoCo 3D verification passing with zero collisions" width="100%"/>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/demo_step4_kuka_ui.gif" alt="Apprendista Streamlit UI showing KUKA LBR iisy verification passed with 7.0 cm clearance and 81 checked configurations" width="96%"/>
  <br/>
  <sub><b>Apprendista Dashboard:</b> Deterministic MuJoCo verification — <code>VERIFICATION PASSED</code> · <code>7.0 cm</code> min clearance · <code>96%</code> max joint utilization · <code>0</code> collisions across <code>81</code> interpolated 6-DoF configurations.</sub>
</p>

---

## Why Apprendista?

> *"The people who know the job don't write robot code."*  
> *"A program I can't read is a program I can't trust."*

In high-mix, low-volume manufacturing SMEs, every new batch or product variant hits the same three bottlenecks:

1. **Line downtime during teaching:** Traditional hand-guiding / teach-pendant programming stops the physical cell on the shop floor and records rigid coordinates tied to a single arm.
2. **The specialist bottleneck:** Non-programmer operators understand the task best, yet must wait for an external integrator whenever a tray shifts, an obstacle is added, or a fragile batch needs slower handling.
3. **The black-box trust gap:** End-to-end neural policies (e.g., VLAs) emit opaque low-level actions that production leads cannot inspect, edit line-by-line, or sign off on before running at production speed.

**Apprendista** bridges human demonstration and industrial reliability: **AI is used to understand the demonstration and surface uncertainty**, while **robot motion is compiled deterministically into inspectable primitives + native KUKA KRL and verified physically in 3D simulation**.

---

## How It Works

```mermaid
flowchart LR
    A["01 · SHOW<br/>Camera + Prompt<br/>(YOLO11 + MediaPipe + HSV)"] --> B["02 · ASK<br/>Ambiguity Gate<br/>(Softmax τ = 0.75)"]
    B -- "Unclear intent<br/>(confidence < 0.75)" --> B1["Operator Clarifies<br/>Targeted Questions"]
    B1 --> B
    B -- "Intent clear" --> C["03 · READ<br/>Typed Primitives<br/>+ KUKA KRL (.src)"]
    C --> D["04 · CHECK<br/>MuJoCo 6-DoF Sim<br/>(Official KUKA CAD)"]
    D -- "FAIL (Collision / Limit)" --> E["1-Click Auto-Fix<br/>(+15 cm Clearance)"]
    E --> D
    D -- "PASS (0 Collisions)" --> F["Ready for<br/>Robot Controller"]
```

### 01 · Show — Prompt-Guided Real-Object & Hand Tracking (`src/prompt_vision.py`, `src/webcam_capture.py`)
- **Bilingual Prompt Parser (EN / IT):** Extracts `pick_class`, `place_class`, `avoid_classes`, colors, and fragility hints using an optional OpenAI-compatible LLM (when configured in `.env`) with an instant deterministic offline NLP fallback.
- **Simultaneous Real-Time Vision:**
  - **YOLO11n** (GPU) detects real tabletop objects (`cup`, `bottle`, `book`, `cell phone`, `mouse`, `bowl`, etc.).
  - **OpenCV HSV Color-Guided Fallback** catches flat or non-COCO prompt targets (e.g., a flat `red book` or fluorescent `highlighter`) while excluding the picked object's current position.
  - **Google MediaPipe 1.5 `HandLandmarker`** tracks a 21-point hand skeleton and palm-normalized pinch state.
- **Fused Grasp Detection & Denoising:** Detects `GRIPPED` / `RELEASED` reliably even under hand occlusion by fusing object displacement (`>4.5%` from resting anchor), hand proximity, and pinch state. Uses **EMA temporal smoothing** (`α = 0.38`), anti-teleport filtering, and multi-frame clustering (`≥6` frames) to eliminate flicker artifacts and ghost objects.
- **Zero-Lag Stream Reader:** Dedicated background capture thread (`CAP_PROP_BUFFERSIZE = 1`) supporting laptop webcams, phone MP4/MOV uploads, or low-latency USB Android camera streams via ADB port forwarding.

### 02 · Ask — Calibrated Ambiguity Gate (`src/compiler.py`)
Inspired by **KnowNo** (*Ren et al., arXiv:2307.01928*), Apprendista pauses before committing whenever intent or safety parameters are ambiguous:
- **Spatial Ambiguity:** Converts 2D Euclidean distances from the demonstrated pick/place point to candidate objects into calibrated probabilities via temperature-scaled Softmax (`T = 0.065 m`). If top-1 confidence drops below **`τ = 0.75`** (~7.1 cm separation margin between two candidates), execution pauses and asks the operator.
- **Semantic & Shop-Floor Ambiguity:** Explicitly checks and asks back on:
  - Relative directions (`"left"` / `"right"`) without a reference frame (operator vs. robot perspective)
  - Obstacle avoidance strategy (lift `+15 cm` over obstacle vs. lateral `MOVE_VIA` detour vs. raw path)
  - Grip force & speed profile for fragile parts (`30%` collaborative + `VERIFY_GRIP` vs. `75%` industrial)
  - Pre-release stabilization dwell (`WAIT 0.5 s`) and execution mode (single run vs. `LOOP_BATCH`)

### 03 · Read — Human-Readable Primitives & Native KUKA KRL (`src/schema.py`, `src/compiler.py`)
No LLM writes machine code. A **deterministic 1-to-1 compiler** synthesizes a dynamic, variable-length Pydantic `RobotProgram` tailored to the task and compiles it directly to downloadable **KUKA KRL (`.src`)** — keeping the intermediate representation brand-neutral so additional backends (e.g., URScript, Fanuc) can plug in cleanly.

<table>
<tr>
<th width="50%">Human-Readable Primitives</th>
<th width="50%">Exported KUKA KRL (<code>.src</code>)</th>
</tr>
<tr>
<td>

```bash
# PROGRAM: job_yolo_cup (12 steps | SINGLE_RUN)
# TASK   : PICK(real_cup) -> PLACE(dest_book) | SPEED=30%

01  HOME        target=HOME             xyz=(+0.350, +0.000, +0.420) vel=60%
02  APPROACH    target=real_cup         xyz=(+0.380, -0.220, +0.340) vel=30%
03  MOVE_DOWN   target=real_cup         xyz=(+0.380, -0.220, +0.110) vel=20%
04  GRASP       target=real_cup         gripper=CLOSE
05  VERIFY_GRIP target=real_cup         gripper=CLOSE
06  LIFT        target=real_cup         xyz=(+0.380, -0.220, +0.340) vel=30%
07  MOVE_SAFE   target=TRANSIT_MID      xyz=(+0.390, +0.010, +0.340) vel=30%
08  APPROACH    target=dest_book        xyz=(+0.400, +0.240, +0.340) vel=30%
09  PLACE       target=dest_book        xyz=(+0.400, +0.240, +0.085) vel=20%
10  WAIT        duration=0.5s
11  RELEASE     target=dest_book        gripper=OPEN
12  HOME        target=HOME             xyz=(+0.350, +0.000, +0.420) vel=60%
```

</td>
<td>

```pascal
DEF JOB_YOLO_CUP()
  ; Generated by Apprendista (Learning from a person)
  BAS (#INITMOV, 0)
  $VEL.CP = 0.30
  SPTP HOME CONT Vel=60 % PDAT1 Tool[1]:ZimmerGripper Base[0]

  ; L02 APPROACH -> real_cup
  SPTP {X 380.0, Y -220.0, Z 340.0, A 0.0, B 180.0, C 0.0} Vel=30 % Tool[1]:ZimmerGripper Base[0]
  ; L03 MOVE_DOWN -> real_cup
  SLIN {X 380.0, Y -220.0, Z 110.0, A 0.0, B 180.0, C 0.0} Vel=20 % Tool[1]:ZimmerGripper Base[0]
  ; L04 GRASP & L05 VERIFY_GRIP
  GRIPPER_SETSTATE(#CLOSE)
  WAIT SEC 0.3
  WAIT FOR $IN[10] ; PartGraspedOK
  ...
  ; L10 WAIT & L11 RELEASE
  WAIT SEC 0.5
  GRIPPER_SETSTATE(#OPEN)
  WAIT SEC 0.3
END
```

</td>
</tr>
</table>

### 04 · Check — Deterministic 6-DoF MuJoCo Verification (`src/sim_verifier.py`, `src/object_library.py`)
- **Official Robot Model:** Uses Apache-2.0 **KUKA LBR iisy 3 R760** visual & collision CAD meshes (`.stl`) and official `A1..A6` joint limits from [`kroshu/kuka_robot_descriptions`](https://github.com/kroshu/kuka_robot_descriptions), fitted with a Zimmer parallel gripper.
- **Dynamic 3D Scene Builder:** Procedurally renders 17+ tabletop and industrial asset types (`cup`, `bottle`, `book`, `highlighter`, `cell phone`, `mouse`, `vial`, `steel bracket`, `fixture`, `tray`, `human_zone`, etc.) with the picked object visibly carried by the gripper.
- **Full-Trajectory Verification:** Interpolates every program segment (~3.5 cm step resolution, ~80+ 6-DoF configurations per run), solves **Damped Least-Squares (DLS) Jacobian IK** with nullspace elbow-up posture regularization, and deterministically checks:
  1. `OUT_OF_REACH` (workspace envelope + IK residual `> 4.5 cm`)
  2. `JOINT_LIMIT` (official `A1..A6` limits `≥ 97.5%`)
  3. `COLLISION` (MuJoCo CAD mesh contacts + analytical obstacle clearance `< 1.5 cm`)
  4. `HUMAN_ZONE_INTRUSION` (operator loading zone boundary)
- **1-Click Auto-Fix:** When a collision is caught, the operator can raise safe transit clearance (`+15 cm`) and re-verify immediately.

<table>
  <tr>
    <th width="50%">SAFE — <code>VERIFICATION PASSED</code></th>
    <th width="50%">UNSAFE — <code>COLLISION CAUGHT BEFORE REAL ARM MOVES</code></th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/demo_kuka_pass.gif" alt="Safe KUKA LBR iisy trajectory passing verification" width="100%"/>
    </td>
    <td align="center">
      <img src="assets/demo_kuka_fail_collision.gif" alt="Unsafe trajectory colliding with red inspection fixture caught by MuJoCo verifier" width="100%"/>
    </td>
  </tr>
</table>

---

## 12-Case Deterministic Check Set

Run `python check_set.py` to reproduce the full offline benchmark (`12/12 = 100.0%`):

| Category | Cases | What Is Tested | Expected Verdict | Result |
| :--- | :---: | :--- | :--- | :---: |
| **CLEAR** (`C01–C04`) | 4 | Unambiguous pick/place trajectories with safe transit clearance | `0` ambiguities + `SIM PASS` | **4 / 4** |
| **AMBIGUOUS** (`A05–A08`) | 4 | Midpoint pick, midpoint tray release, relative `"left tray"`, fragile part + low clearance | `ASK-BACK` triggered (`< 0.75`) | **4 / 4** |
| **UNSAFE** (`U09–U12`) | 4 | Direct fixture collision, out-of-reach target, operator loading-zone intrusion, fixture top graze | `SIM FAIL` with exact line # | **4 / 4** |

---

## Real vs. Simulated Transparency

| Component | Status Today | Production Drop-In |
| :--- | :--- | :--- |
| Prompt Parser (EN/IT) | **Real** (local offline NLP + optional LLM) | Same |
| Real Object & Hand Tracking (`YOLO11n` + `MediaPipe 1.5` + `HSV`) | **Real** (runs live on local GPU/CPU) | Calibrated RGB-D camera for native metric depth |
| Calibrated Ambiguity Gate (`τ = 0.75`) | **Real** (deterministic Softmax + safety rules) | Conformal calibration on shop-floor changeover logs |
| Readable Primitives + KUKA KRL (`.src`) Compiler | **Real** (generated per run) | Additional post-processors (URScript, Fanuc, ABB) |
| 6-DoF Physics & CAD Collision Check (`MuJoCo` + KUKA STL) | **Real** (100% offline deterministic) | Same + direct KRC5 / vendor controller handoff |
| 3D Depth Sensor & Physical KRC5 Deployment | **Simulated today** (2D→3D cell mapping) | Hand-eye calibrated RGB-D camera + physical KRC5 |

---

## Quickstart

### 1. Create Environment & Install Dependencies
```bash
conda create -n physical_ai python=3.11 -y
conda activate physical_ai
pip install -r requirements.txt
```

### 2. Run the 12-Case Deterministic Benchmark
```bash
python check_set.py
```

### 3. Launch the Interactive Demo Dashboard
```bash
streamlit run app.py
```

- Works **100% offline** out of the box (preset SME demos, phone video upload, laptop webcam `0`, or Android IP Webcam stream via USB ADB tunnel `http://127.0.0.1:8080/video`).
- Optionally copy `.env.example` to `.env` to enable an OpenAI-compatible or local LM Studio LLM for prompt parsing.

---

## Repository Structure

```text
Apprendista/
├── app.py                     # Streamlit 4-step interactive demo dashboard
├── check_set.py               # 12-case deterministic benchmark (CLEAR / AMBIGUOUS / UNSAFE)
├── requirements.txt           # Python dependencies
├── assets/                    # Demo GIFs embedded in this README
├── models/
│   ├── yolo11n.pt             # YOLO11n real-object detector weights
│   ├── hand_landmarker.task   # Google MediaPipe 1.5 21-pt hand landmarker
│   └── kuka_lbr_iisy3_r760/   # Official Apache-2.0 KUKA LBR iisy visual & collision STLs
└── src/
    ├── schema.py              # Pydantic schemas + deterministic KUKA KRL (.src) exporter
    ├── prompt_vision.py       # EN/IT prompt parser + YOLO11 + HSV fallback + MediaPipe tracker
    ├── webcam_capture.py      # Threaded zero-lag camera reader + MediaPipe AR bench tracker
    ├── compiler.py            # Trajectory segmentation, Ask-Back gate (τ=0.75), primitive synthesis
    ├── object_library.py      # Procedural 3D MuJoCo asset library (17+ real object classes)
    └── sim_verifier.py        # 6-DoF DLS Jacobian IK + MuJoCo collision & joint-limit verifier
```

---

## Team & Credits

- **Viktorija Nikolovska** — Product, Pitch & Business Strategy · [LinkedIn](https://www.linkedin.com/in/vnikolovska/)
- **Andrea Leonardi** — Robotics Pipeline, Vision & MuJoCo Simulation · [LinkedIn](https://www.linkedin.com/in/andrea-l-84998a133/)

### Open-Source & Research Acknowledgments
- **KUKA LBR iisy 3 R760 CAD & Kinematics:** [`kroshu/kuka_robot_descriptions`](https://github.com/kroshu/kuka_robot_descriptions) (Apache-2.0)
- **Ambiguity Gating Inspiration:** Ren et al., *Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners (KnowNo)*, [arXiv:2307.01928](https://arxiv.org/abs/2307.01928)
- **Core Stack:** [MuJoCo](https://mujoco.org/), [Ultralytics YOLO11](https://docs.ultralytics.com/), [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), [OpenCV](https://opencv.org/), [Pydantic](https://docs.pydantic.dev/), [Streamlit](https://streamlit.io/)
