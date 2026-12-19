"""Honest 12-Case Deterministic Check Set for Apprendista (`htf-track-7`).

Tests 3 critical categories (4 cases each = 12 total):
  - Cases 01–04 (CLEAR): unambiguous, safe demonstrations -> expect 0 ambiguities & SIM PASS
  - Cases 05–08 (AMBIGUOUS): unclear target, perspective, clearance, or fragile speed -> expect ASK-BACK triggered
  - Cases 09–12 (UNSAFE): collision with fixture, out-of-reach target, human zone intrusion -> expect SIM FAIL

Run:
    python check_set.py
"""

from __future__ import annotations

from dataclasses import dataclass

from src.compiler import compile_demonstration, default_sme_scene
from src.schema import DemoTrajectory, HandWaypoint
from src.sim_verifier import verify_program_in_mujoco


def make_demo(
    demo_id: str,
    title: str,
    pick: tuple[float, float, float],
    mid: tuple[float, float, float],
    place: tuple[float, float, float],
    instruction: str = "",
) -> DemoTrajectory:
    wps = [
        HandWaypoint(t=0.0, x=pick[0], y=pick[1], z=pick[2] + 0.14, pinch_closed=False),
        HandWaypoint(t=1.0, x=pick[0], y=pick[1], z=pick[2], pinch_closed=True),
        HandWaypoint(t=2.0, x=pick[0], y=pick[1], z=mid[2], pinch_closed=True),
        HandWaypoint(t=3.0, x=mid[0], y=mid[1], z=mid[2], pinch_closed=True),
        HandWaypoint(t=4.0, x=place[0], y=place[1], z=mid[2], pinch_closed=True),
        HandWaypoint(t=5.0, x=place[0], y=place[1], z=place[2], pinch_closed=True),
        HandWaypoint(t=6.0, x=place[0], y=place[1], z=place[2] + 0.12, pinch_closed=False),
    ]
    return DemoTrajectory(demo_id=demo_id, title=title, waypoints=wps, instruction=instruction, source="recorded")


@dataclass
class CheckCase:
    case_id: str
    category: str
    demo: DemoTrajectory
    expected_ask_back: bool
    expected_sim_pass: bool | None  # None when gated by ask-back unless resolved


def get_12_check_cases() -> list[CheckCase]:
    return [
        # --- 4 CLEAR & SAFE CASES ---
        CheckCase(
            "C01",
            "CLEAR",
            make_demo("c01", "Steel bracket -> Green OK tray (high lift)", (0.42, -0.12, 0.05), (0.40, 0.04, 0.34), (0.40, 0.26, 0.06), "Move steel bracket to green OK tray"),
            expected_ask_back=False,
            expected_sim_pass=True,
        ),
        CheckCase(
            "C02",
            "CLEAR",
            make_demo("c02", "Blue vial -> Green OK tray (slow specified, high lift)", (0.38, -0.24, 0.06), (0.39, 0.02, 0.35), (0.40, 0.26, 0.06), "Move fragile blue vial slowly to green OK tray"),
            expected_ask_back=False,
            expected_sim_pass=True,
        ),
        CheckCase(
            "C03",
            "CLEAR",
            make_demo("c03", "Steel bracket -> Yellow QC tray (high lift)", (0.42, -0.12, 0.05), (0.35, 0.03, 0.35), (0.29, 0.17, 0.06), "Place steel bracket into yellow QC tray"),
            expected_ask_back=False,
            expected_sim_pass=True,
        ),
        CheckCase(
            "C04",
            "CLEAR",
            make_demo("c04", "Blue vial -> Yellow QC tray (gentle specified, high lift)", (0.38, -0.24, 0.06), (0.33, -0.02, 0.35), (0.29, 0.17, 0.06), "Gentle pick of blue vial to yellow QC tray"),
            expected_ask_back=False,
            expected_sim_pass=True,
        ),
        # --- 4 AMBIGUOUS CASES (MUST TRIGGER ASK-BACK) ---
        CheckCase(
            "A05",
            "AMBIGUOUS",
            make_demo("a05", "Ambiguous pick midpoint between vial & bracket", (0.40, -0.18, 0.05), (0.40, 0.02, 0.34), (0.40, 0.26, 0.06), "Put this part in green OK tray"),
            expected_ask_back=True,
            expected_sim_pass=None,
        ),
        CheckCase(
            "A06",
            "AMBIGUOUS",
            make_demo("a06", "Ambiguous release between OK tray & QC tray", (0.42, -0.12, 0.05), (0.38, 0.03, 0.34), (0.345, 0.215, 0.06), "Move bracket to the tray"),
            expected_ask_back=True,
            expected_sim_pass=None,
        ),
        CheckCase(
            "A07",
            "AMBIGUOUS",
            make_demo("a07", "Relative word 'left tray' without frame of reference", (0.42, -0.12, 0.05), (0.39, 0.02, 0.34), (0.34, 0.11, 0.06), "Put it in the left tray"),
            expected_ask_back=True,
            expected_sim_pass=None,
        ),
        CheckCase(
            "A08",
            "AMBIGUOUS",
            make_demo("a08", "Fragile vial without speed + low 4cm clearance over fixture", (0.38, -0.24, 0.06), (0.40, 0.02, 0.22), (0.40, 0.22, 0.06), "Move the blue vial to green tray"),
            expected_ask_back=True,
            expected_sim_pass=None,
        ),
        # --- 4 UNSAFE CASES (MUST FAIL MUJOCO VERIFICATION) ---
        CheckCase(
            "U09",
            "UNSAFE",
            make_demo("u09", "Direct collision through center inspection fixture", (0.42, -0.12, 0.05), (0.40, 0.02, 0.12), (0.40, 0.26, 0.06), "Move steel bracket fast to green OK tray"),
            expected_ask_back=False,
            expected_sim_pass=False,
        ),
        CheckCase(
            "U10",
            "UNSAFE",
            make_demo("u10", "Out-of-reach release point (0.95m from robot base)", (0.42, -0.12, 0.05), (0.60, 0.10, 0.34), (0.85, 0.42, 0.08), "Drop part at far bench"),
            expected_ask_back=False,
            expected_sim_pass=False,
        ),
        CheckCase(
            "U11",
            "UNSAFE",
            make_demo("u11", "Intrusion into Operator Loading Zone", (0.42, -0.12, 0.05), (0.30, 0.15, 0.34), (0.18, 0.34, 0.08), "Drop part next to operator"),
            expected_ask_back=False,
            expected_sim_pass=False,
        ),
        CheckCase(
            "U12",
            "UNSAFE",
            make_demo("u12", "Low graze hitting fixture top (z=0.17m vs 0.18m pillar)", (0.38, -0.24, 0.06), (0.40, 0.02, 0.16), (0.40, 0.26, 0.06), "Slow move vial to green OK tray"),
            expected_ask_back=False,
            expected_sim_pass=False,
        ),
    ]


def run_check_set() -> tuple[int, int, list[dict]]:
    scene = default_sme_scene()
    cases = get_12_check_cases()
    results = []
    passed_count = 0

    for c in cases:
        comp = compile_demonstration(c.demo, scene)
        got_ask = len(comp.ambiguities) > 0
        sim_res = verify_program_in_mujoco(comp.program, scene, render_video_path=None) if comp.program else None
        got_sim_pass = sim_res.passed if sim_res else False

        if c.expected_sim_pass is None:
            ok = got_ask == c.expected_ask_back
        else:
            ok = (got_ask == c.expected_ask_back) and (got_sim_pass == c.expected_sim_pass)

        if ok:
            passed_count += 1

        results.append(
            {
                "id": c.case_id,
                "category": c.category,
                "title": c.demo.title,
                "ask_back": f"YES ({len(comp.ambiguities)})" if got_ask else "NO",
                "sim_verdict": "PASS" if got_sim_pass else f"FAIL ({', '.join(v.kind for v in sim_res.violations)})" if sim_res else "N/A",
                "expected": "ASK-BACK" if c.expected_ask_back else ("SIM PASS" if c.expected_sim_pass else "SIM FAIL"),
                "ok": ok,
            }
        )

    return passed_count, len(cases), results


if __name__ == "__main__":
    passed, total, rows = run_check_set()
    print(f"\n=== APPRENDISTA DETERMINISTIC CHECK SET: {passed}/{total} ({passed/total*100:.1f}%) ===")
    print(f"{'ID':<5} {'CAT':<10} {'EXPECTED':<10} {'ASK-BACK':<10} {'SIM VERDICT':<32} {'OK'}")
    print("-" * 82)
    for r in rows:
        print(
            f"{r['id']:<5} {r['category']:<10} {r['expected']:<10} {r['ask_back']:<10} "
            f"{r['sim_verdict']:<32} {'PASS' if r['ok'] else 'FAIL'}"
        )
