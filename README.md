# Apprendista — From a Shown Job to a Checked Cobot Program

Track: **Learning from a person** (`htf-track-7`) — *Hack the Future · Robotics & Physical AI (OGR Torino, 19/12/2026)* `[verified: Control8]`

## What it does
1. **Show (offline webcam or recorded hand demo):** captures pick-and-place hand trajectory via MediaPipe / OpenCV.
2. **Ambiguity Gate (Ask-Back):** computes calibrated candidate confidences (inspired by KnowNo) and asks targeted clarifying questions whenever target, perspective, obstacle clearance, or fragile speed is unclear.
3. **Human-Readable Program + KUKA KRL Export:** compiles the demonstration into inspectable primitives (`APPROACH`, `GRASP`, `MOVE_SAFE`, `PLACE`) and exports KUKA KRL (`.src`) for LBR iisy + Zimmer gripper.
4. **Deterministic MuJoCo 6-DoF Verification:** runs 6-DoF Jacobian IK, joint-limit checks (`A1..A6`), obstacle collision detection, and operator-zone intrusion checks (`PASS/FAIL`) with 3D MP4 replay — 100% offline.

## Quickstart (Conda `physical_ai`)

```powershell
conda activate physical_ai
python check_set.py        # runs 12-case deterministic benchmark (CLEAR / AMBIGUOUS / UNSAFE)
streamlit run app.py       # launches live interactive demo UI
```

See [HACK.md](HACK.md) for the live 8hack canvas, SPOF table, and verification log.
