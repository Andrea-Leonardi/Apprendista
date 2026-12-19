"""Procedural 3D Asset Library for MuJoCo (`Apprendista`).

Maps real YOLO11-detected tabletop classes (bottle, cup, cell phone, mouse, book, bowl, apple,
remote, keyboard...) and SME preset items (vial, steel bracket, industrial tray, inspection column)
into recognizable multi-part 3D MuJoCo geometries — 100% offline, zero external mesh bugs,
with exact collision envelopes preserved for deterministic verification.
"""

from __future__ import annotations

from .schema import WorkspaceObject


def _infer_kind(o: WorkspaceObject) -> str:
    if o.mesh_kind:
        return o.mesh_kind.lower().strip()
    txt = f"{o.id} {o.label}".lower()
    for key in (
        "highlighter",
        "marker",
        "bottle",
        "cup",
        "cell phone",
        "cell_phone",
        "phone",
        "mouse",
        "book",
        "bowl",
        "apple",
        "orange",
        "remote",
        "keyboard",
        "vial",
        "steel",
        "bracket",
        "fixture",
        "tray",
        "human",
    ):
        if key in txt:
            return key
    return o.role


def render_object_geoms_xml(o: WorkspaceObject, prefix: str = "", include_collision: bool = True) -> str:
    """Return MuJoCo `<geom>` elements centered around local origin (0, 0, 0) for a body placed at (o.x, o.y, o.z)."""
    kind = _infer_kind(o)
    r, g, b = o.color_rgb
    name_base = f"{prefix}{o.id}"
    is_obs = (o.role == "obstacle") and include_collision
    col_geom = ""
    if is_obs:
        # Exact invisible collision cylinder so MuJoCo collision detection stays 100% deterministic
        col_geom = (
            f'      <geom name="obs_{o.id}" type="cylinder" pos="0 0 0" '
            f'size="{o.radius:.3f} {o.height * 0.5:.3f}" rgba="1 0 0 0" contype="1" conaffinity="1"/>\n'
        )

    if kind in ("highlighter", "marker"):
        # 3D chisel-tip fluorescent highlighter lying/standing with black cap
        cr, cg, cb = o.color_rgb
        return col_geom + (
            f'      <geom name="{name_base}_body" type="box" pos="0 0 0" size="0.011 0.048 0.008" '
            f'rgba="{cr:.2f} {cg:.2f} {cb:.2f} 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_cap" type="box" pos="0 0.056 0" size="0.0115 0.014 0.0085" '
            f'rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("bottle",):
        # Realistic 3D water bottle: glossy blue body + tapered shoulder + neck + white cap
        h = max(0.11, o.height)
        rad = min(0.030, max(0.022, o.radius * 0.75))
        return col_geom + (
            f'      <geom name="{name_base}_body" type="cylinder" pos="0 0 {-h*0.14:.3f}" size="{rad:.3f} {h*0.34:.3f}" '
            f'rgba="0.18 0.56 0.94 0.88" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_label" type="cylinder" pos="0 0 {-h*0.12:.3f}" size="{rad+0.001:.3f} {h*0.12:.3f}" '
            f'rgba="0.96 0.97 0.99 0.95" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_shoulder" type="sphere" pos="0 0 {h*0.18:.3f}" size="{rad*0.95:.3f}" '
            f'rgba="0.18 0.56 0.94 0.88" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_neck" type="cylinder" pos="0 0 {h*0.30:.3f}" size="{rad*0.42:.3f} {h*0.10:.3f}" '
            f'rgba="0.22 0.62 0.96 0.90" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_cap" type="cylinder" pos="0 0 {h*0.42:.3f}" size="{rad*0.48:.3f} {h*0.05:.3f}" '
            f'rgba="0.95 0.95 0.97 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("vial",):
        # Pharma glass vial with aluminum crimp collar & blue flip-off cap
        return col_geom + (
            f'      <geom name="{name_base}_glass" type="cylinder" pos="0 0 -0.008" size="0.022 0.036" '
            f'rgba="0.22 0.58 0.96 0.85" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_crimp" type="cylinder" pos="0 0 0.032" size="0.015 0.007" '
            f'rgba="0.82 0.84 0.88 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_cap" type="cylinder" pos="0 0 0.042" size="0.017 0.005" '
            f'rgba="0.10 0.35 0.88 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("cup",):
        # 3D ceramic mug with dark coffee inside + side handle
        return col_geom + (
            f'      <geom name="{name_base}_mug" type="cylinder" pos="0 0 0.018" size="0.036 0.042" '
            f'rgba="0.96 0.94 0.90 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_coffee" type="cylinder" pos="0 0 0.058" size="0.030 0.003" '
            f'rgba="0.26 0.16 0.10 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_handle_top" type="capsule" fromto="0.034 0 0.038 0.054 0 0.034" size="0.006" '
            f'rgba="0.94 0.92 0.88 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_handle_mid" type="capsule" fromto="0.054 0 0.034 0.054 0 0.002" size="0.006" '
            f'rgba="0.94 0.92 0.88 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_handle_bot" type="capsule" fromto="0.054 0 0.002 0.034 0 -0.002" size="0.006" '
            f'rgba="0.94 0.92 0.88 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("cell phone", "cell_phone", "phone"):
        # 3D modern smartphone (standing slightly or lying flat with camera island + glowing screen)
        if o.role == "obstacle":
            # Standing upright on dock/stand so its obstacle height is visually obvious
            h2 = max(0.06, o.height * 0.45)
            return col_geom + (
                f'      <geom name="{name_base}_frame" type="box" pos="0 0 0" size="0.038 0.008 {h2:.3f}" '
                f'rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>\n'
                f'      <geom name="{name_base}_screen" type="box" pos="0 -0.0085 0" size="0.033 0.001 {h2*0.88:.3f}" '
                f'rgba="0.08 0.22 0.42 1" contype="0" conaffinity="0"/>\n'
                f'      <geom name="{name_base}_cam" type="box" pos="0.015 0.009 {h2*0.55:.3f}" size="0.013 0.002 0.015" '
                f'rgba="0.06 0.07 0.09 1" contype="0" conaffinity="0"/>'
            )
        return col_geom + (
            f'      <geom name="{name_base}_frame" type="box" pos="0 0 0" size="0.038 0.072 0.007" '
            f'rgba="0.14 0.16 0.20 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_screen" type="box" pos="0 0 0.0075" size="0.033 0.065 0.001" '
            f'rgba="0.10 0.28 0.52 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("mouse",):
        # 3D ergonomic computer mouse with scroll wheel
        return col_geom + (
            f'      <geom name="{name_base}_body" type="ellipsoid" pos="0 0 0" size="0.032 0.052 0.020" '
            f'rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_wheel" type="cylinder" pos="0 0.020 0.018" euler="0 1.5708 0" size="0.007 0.004" '
            f'rgba="0.95 0.42 0.08 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("book",):
        # 3D hardcover book / industrial box with white pages block (uses object color_rgb, e.g. red book!)
        cr, cg, cb = o.color_rgb
        return col_geom + (
            f'      <geom name="{name_base}_cover" type="box" pos="0 0 0" size="0.072 0.095 0.016" '
            f'rgba="{cr:.2f} {cg:.2f} {cb:.2f} 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_pages" type="box" pos="0.004 0 0" size="0.068 0.090 0.013" '
            f'rgba="0.96 0.95 0.92 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("bowl",):
        # 3D rimmed bowl
        return col_geom + (
            f'      <geom name="{name_base}_base" type="cylinder" pos="0 0 -0.010" size="0.055 0.014" '
            f'rgba="0.22 0.68 0.62 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_rim" type="cylinder" pos="0 0 0.012" size="0.068 0.008" '
            f'rgba="0.26 0.74 0.68 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_inner" type="cylinder" pos="0 0 0.018" size="0.058 0.004" '
            f'rgba="0.15 0.45 0.42 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("apple", "orange"):
        col = "0.86 0.16 0.14 1" if kind == "apple" else "0.96 0.52 0.08 1"
        return col_geom + (
            f'      <geom name="{name_base}_fruit" type="sphere" pos="0 0 0" size="0.036" '
            f'rgba="{col}" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_stem" type="capsule" fromto="0 0 0.034 0.005 0 0.048" size="0.003" '
            f'rgba="0.35 0.22 0.10 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_leaf" type="ellipsoid" pos="0.012 0 0.042" size="0.012 0.006 0.003" '
            f'rgba="0.20 0.72 0.24 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("steel", "bracket"):
        # Machined industrial steel L-bracket part
        return col_geom + (
            f'      <geom name="{name_base}_base" type="box" pos="0 0 -0.018" size="0.028 0.024 0.008" '
            f'rgba="0.58 0.62 0.68 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_wall" type="box" pos="-0.018 0 0.006" size="0.009 0.024 0.024" '
            f'rgba="0.52 0.56 0.62 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_bolt" type="cylinder" pos="0.010 0 -0.007" size="0.006 0.005" '
            f'rgba="0.22 0.24 0.28 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("fixture",):
        # Industrial inspection fixture column with red safety housing & sensor head
        h2 = o.height * 0.5
        return col_geom + (
            f'      <geom name="{name_base}_foot" type="cylinder" pos="0 0 {-h2+0.012:.3f}" size="{o.radius*1.05:.3f} 0.012" '
            f'rgba="0.18 0.20 0.24 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_col" type="cylinder" pos="0 0 0" size="{o.radius*0.85:.3f} {h2*0.86:.3f}" '
            f'rgba="0.86 0.20 0.20 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_head" type="box" pos="0 0 {h2-0.014:.3f}" size="{o.radius*0.82:.3f} {o.radius*0.82:.3f} 0.014" '
            f'rgba="0.16 0.18 0.22 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("tray",):
        # Industrial kitting tray with raised perimeter walls
        rad = o.radius
        wall_h = 0.014
        return col_geom + (
            f'      <geom name="{name_base}_floor" type="box" pos="0 0 -0.006" size="{rad:.3f} {rad:.3f} 0.005" '
            f'rgba="{r:.2f} {g:.2f} {b:.2f} 0.95" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_w1" type="box" pos="{rad-0.005:.3f} 0 0.004" size="0.005 {rad:.3f} {wall_h:.3f}" '
            f'rgba="{r*0.82:.2f} {g*0.82:.2f} {b*0.82:.2f} 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_w2" type="box" pos="{-rad+0.005:.3f} 0 0.004" size="0.005 {rad:.3f} {wall_h:.3f}" '
            f'rgba="{r*0.82:.2f} {g*0.82:.2f} {b*0.82:.2f} 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_w3" type="box" pos="0 {rad-0.005:.3f} 0.004" size="{rad:.3f} 0.005 {wall_h:.3f}" '
            f'rgba="{r*0.82:.2f} {g*0.82:.2f} {b*0.82:.2f} 1" contype="0" conaffinity="0"/>\n'
            f'      <geom name="{name_base}_w4" type="box" pos="0 {-rad+0.005:.3f} 0.004" size="{rad:.3f} 0.005 {wall_h:.3f}" '
            f'rgba="{r*0.82:.2f} {g*0.82:.2f} {b*0.82:.2f} 1" contype="0" conaffinity="0"/>'
        )

    if kind in ("human", "human_zone"):
        return (
            f'      <geom name="hzone_{o.id}" type="cylinder" pos="0 0 {0.004 - o.z:.3f}" '
            f'size="{o.radius:.3f} 0.004" rgba="0.95 0.50 0.10 0.48" contype="0" conaffinity="0"/>\n'
            f'      <geom name="hzone_{o.id}_ring" type="cylinder" pos="0 0 {0.007 - o.z:.3f}" '
            f'size="{o.radius*0.72:.3f} 0.002" rgba="0.98 0.72 0.20 0.65" contype="0" conaffinity="0"/>'
        )

    # Generic sleek industrial cylinder fallback
    return col_geom + (
        f'      <geom name="{name_base}_gen" type="cylinder" pos="0 0 0" '
        f'size="{o.radius * 0.72:.3f} {o.height * 0.5:.3f}" rgba="{r:.2f} {g:.2f} {b:.2f} 1" '
        f'specular="0.4" contype="0" conaffinity="0"/>'
    )
