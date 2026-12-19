# HACK.md — Apprendista (Learning from a Person)

> The team's single source of truth for the day. Updated by the team and by 8hack. Every fact carries
> a marker: `[verified: source]` · `[declared]` · `[unverified]`. An empty section says
> `MISSING — needed before <phase>`.

Team: Andrea Leonardi & Vicktoria (platform project: `Chemkha, Leonardi & Tulkinov` `[verified: Control8]`) · Builder: Andrea Leonardi · Business owner / Presenter / Video: Vicktoria · Researcher: Andrea & Vicktoria
Track: Learning from a person (`htf-track-7`) `[verified: Control8]`
Clock: video & abstract at 13:30 · pitch at 17:15 `[verified: Control8 get_event_clock]` · Credits left: paused (own keys / local RTX 4070) `[verified: Control8]` · Official rubric: SKILL.md §2a

## Selection criteria (written before the ideas)
1. Can we demo the full core loop end-to-end on one laptop (RTX 4070) by 17:15 without depending on paid licenses or venue Wi-Fi?
2. Does it hit all three technical requirements of `htf-track-7` (shown job -> readable program -> checked in simulation + ask back what is unclear)?
3. Does it address the concrete SME buyer objection ("a program I cannot read is a program I cannot trust")?

## Shortlist and gate
| Idea | Potential | Readiness | Flags | Verdict |
|------|-----------|-----------|-------|---------|
| Offline webcam demo -> readable program -> ambiguity ask-back -> MuJoCo sim check | 73/100 | 85/100 | ok | BUILD IT |

Chosen: Offline webcam demo -> readable program -> ambiguity ask-back -> MuJoCo sim check (`scripts/score.py`: P1=4, P2=3, P3=5, P4=3, P5=3 · R1=4, R2=4, R3=4, R4=5) — covers all three documented market gaps and runs 100% locally.

## The 8hack canvas

### Q1 · Problem
Production leads in high-mix, low-volume SMEs lose line uptime and external integrator spend `[unverified]` at every product changeover; today they wait for a robotics specialist or stop the cell to hand-guide rigid coordinates on the teach pendant `[declared: KUKA / track audience]`.

### Q2 · Focus
We focus on steps 1–3 of cobot changeover (**demonstrate job offline -> disambiguate unclear intent -> verify readable program in simulation**) for high-mix SME pick-and-place / kitting cells. We explicitly ignore: force-control insertion, deformable parts, and live physical KRC5 field deployment today.

### Q3 · UVP to test
For production leads in high-mix SMEs who cannot afford integrator delays or opaque black-box policies at every batch changeover, **Apprendista** turns a 15-second offline webcam demonstration into a readable, simulation-verified robot program — unlike vendor hand-guiding (rigid coordinates, stops the line) or open VLA policies (opaque actions) — because it compiles hand trajectories into typed primitives, asks back when ambiguous, and runs deterministic collision/joint-limit checks in MuJoCo before execution.
Hypothesis: We believe non-programmer operators/mentors will trust and prefer a readable, simulation-checked program with targeted ask-back over opaque playback because they can inspect every step and catch unsafe or ambiguous intents before the arm moves.
Test today: (1) Deterministic 12-case check set (4 clear, 4 ambiguous, 4 unsafe); (2) 3 proxy interviews at lunch with KUKA/robotics practitioners in the room.
Kill criterion (ex-ante): <75% on the 12-case check set OR <2 of 3 practitioners confirming changeover reprogramming + lack of pre-run verification as a real SME pain -> narrow the wedge. Result: pending.

### Q4 · USPs
1. Changeover stops the line & needs a specialist -> offline webcam demo compiled into human-readable primitives (`APPROACH`, `GRASP`, `MOVE_SAFE`, `PLACE` + KUKA KRL export) -> operator teaches next batch offline and inspects every line · proof: live webcam-to-code demo · vs KUKA hand-guiding & openpi · angle: outcome
2. Ambiguous demonstrations cause wrong runs -> calibrated ambiguity gate asks targeted questions before committing (inspired by KnowNo `[verified: arXiv:2307.01928]`) -> fewer wrong runs on the real arm · proof: 12-case check set · vs Standard Bots / UR / Micropsi · angle: mechanism
3. Unchecked trajectories risk collisions & joint-limit faults -> deterministic MuJoCo 6-DoF physics verification (`PASS/FAIL` with exact failing line) before deployment · proof: live 3D simulation check · vs teach-pendant trial-and-error · angle: proof
4. Vendor lock-in across robot brands -> neutral intermediate program compiled from open robot models (`kuka_robot_descriptions` Apache-2.0 `[verified: track library]`) -> one workflow across arms · proof: KRL export + MuJoCo model · vs vendor-locked tooling · angle: alternative

### Q5 · Single points of failure
| # | Component | How it fails | L/M/H | Impact | Mitigation | Owner | By |
|---|-----------|--------------|-------|--------|------------|-------|----|
| D1 | Webcam lighting / hand occlusion at OGR | Tracker loses hand keypoints | M | demo | Built-in recorded real trajectories + tabletop high-contrast fallback | Andrea | 16:00 |
| D2 | Venue Wi-Fi / external LLM API | Timeout or rate limit during demo | M | demo | 100% offline deterministic compiler + ambiguity gate + local MuJoCo | Andrea | 14:00 |
| D3 | KUKA `iiQWorks.Sim` license unavailable | Cannot open 3D sim in KUKA app | H | demo | Local 6-DoF KUKA-geometry MuJoCo simulator + KUKA KRL `.src` export | Andrea | 12:45 |
| V1 | Riskiest assumption: offline webcam + ask-back yields reliable checked programs | Too noisy for real tolerances | M | thesis | 12-case check set today + next-week physical cell test | Andrea | 16:15 |
| V2 | Native-feature risk (KUKA / Wandelbots add ask-back + sim check) | Vendors ship equivalent feature | M | thesis | Multi-vendor neutral compiler + real SME ambiguity dataset | Vicktoria | post-event |

### Q6 · First things to build
| # | Build | Proves | Done when | Time box | Status |
|---|-------|--------|-----------|----------|--------|
| 1 | Walking skeleton (`schema.py`, `compiler.py`, `sim_verifier.py`) | End-to-end flow runs offline | Runs locally, outputs KRL + MuJoCo PASS/FAIL + MP4 | 35 min | done |
| 2 | Riskiest piece: Ambiguity Ask-Back + interactive resolution | Unclear demos trigger targeted question | Resolves 2-tray / obstacle / perspective ambiguity live | 30 min | done |
| 3 | Check set (`check_set.py`, 12 cases) | Honest quantitative score | Script prints `12/12` table | 25 min | done |
| 4 | Demo UI (`app.py`, Streamlit + live webcam capture) | Jury sees full loop in <60s | Runs 3x in a row with live + preset demos | 35 min | done (test live next) |
| 5 | Fallbacks & backup recording | Survives Wi-Fi/lighting failure | Runs with Wi-Fi off + backup MP4 ready | 20 min | in_progress |

Cut list: live physical KRC5 cable deployment, auth/login screens, VLA training from scratch, multi-robot orchestration.

### Q7 · Target audience
Segment: High-mix, low-volume SME manufacturers (packaging, metalworking, assembly) with cobots and no in-house robotics programmer `[unverified]`. Secondary channel: system integrators commissioning cobot cells.
Bottom-up size: 603,307 industrial robots installed in 2025 (+11%), 655,000 forecast in 2026, 5,079,078 operational stock `[verified: IFR World Robotics 2026]`. Specific SME high-mix share: `[unverified]`.
Persona — Production lead: runs a cobot cell with frequent batch changes · job: deploy a worker's task without waiting for an integrator · trigger: new SKU/batch or operator turnover · where: SME manufacturing plants · objection: "A program I cannot read is a program I cannot trust" `[verified: track audience]`.
Buyer vs user: Plant manager / SME owner pays (or system integrator licenses); production lead / operator uses.
Where we reach ten of them next week: industrial associations & Piedmont/Emilia cobot integrators + KUKA contacts met at OGR Torino.

### Q8 · Moat technologies
| Technology | Commodity / differentiator | Today (in the demo) | Target (hard to copy) | Measured by | Horizon |
|------------|----------------------------|---------------------|-----------------------|-------------|---------|
| Hand tracking | Commodity | MediaPipe / OpenCV | Calibrated tabletop RGB-D | mm accuracy | This week |
| Calibrated ambiguity detection (Ask-Back) | Differentiator | Distance-softmax confidence gate | Conformal-prediction model trained on real SME changeover ambiguities | False-proceed rate < 2% | 3 months |
| Multi-vendor Program Compiler & Sim Verifier | Differentiator | Typed primitives + MuJoCo 6-DoF check + KRL export | Certified multi-brand compiler (KUKA/UR/Fanuc) | Check-set PASS/FAIL recall | 6–12 months |

Copy test: A strong team could copy a basic webcam demo in a weekend; they could not easily copy a calibrated shop-floor ambiguity dataset and verified multi-brand compiler validated with integrators. Today the moat is a plan, not a fact.

## Landscape (as of 2026-12-19)
Baseline from track market research `[verified: track landscape]`: KUKA LBR iisy, Universal Robots PolyScope X, Standard Bots, Micropsi MIRAI, Wandelbots NOVA, Intrinsic Flowstate, and `openpi`. Documented gaps: (1) no vendor documents pre-run verification of demonstrated programs, (2) none asks back on ambiguous demonstrations, (3) open VLAs emit opaque actions rather than readable code.

## Evidence log
| When | Who (role, real or proxy) | Verbatim quote or observation | Assumption: confirmed / refuted / unclear |
|------|---------------------------|-------------------------------|-------------------------------------------|
| Pending lunch | KUKA technician / mentor in room | MISSING — collect 2–3 quotes at lunch (12:45–13:15) | unclear |

## Verification log
| When | What an agent produced | What a human checked, and how | What the agent got wrong, and how we caught it |
|------|------------------------|-------------------------------|------------------------------------------------|
| 12:07 | Gate self-assessment via `scripts/score.py` | Verified output: Potential 73/100, Readiness 85/100, Verdict BUILD IT | None |
| 12:08 | Gate 1 abstract | Verified character count via Python (`1103` <= `1200` chars) | First draft was 1198 chars (too close to 1200 with CRLF); trimmed to 1103 |
| 12:15 | MuJoCo 6-DoF verifier (`sim_verifier.py`) | Ran `check_set.py` (12 cases) | Caught missing `<compiler angle="radian"/>` (joints defaulted to ±3 deg -> 8/12) and real forearm-fixture collision on `tray_qc` (10/12); fixed layout & verified 12/12 |
| 15:24 | Official KUKA LBR iisy 3 R760 CAD meshes + YOLO11 real-object tracker | Rendered 3D preview & ran `check_set.py` + EN/IT prompt tests | Caught A5 wrist limit with negative nullspace bias and `link_6` connector box collision on `part_steel`; tuned nullspace IK & layout -> verified 12/12 |

## Checkpoints
- 1st: MISSING — update after 13:30 Gate 1
- 2nd (feature freeze): MISSING — update around 16:15

## Pitch
MISSING — build after Phase II selection (13:30).

## Next week
MISSING — fill after final demos.
