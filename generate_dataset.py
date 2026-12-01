"""Synthetic dataset generator: part description -> 3D tool calls -> 2D drawing tool calls.

Every row is built from a parametric part, so the 3D build steps, the analytic volume/bbox (used later to
verify FreeCAD's result) and the drawing layout are all known exactly. No external data needed for v0.

Usage:
    python generate_dataset.py --n 6000 --out data --seed 0
"""
import argparse
import json
import math
import os
import random

from tools import (PAPERS, SCALES, SCALE_VALUES, render_tool_signatures, validate_trace)

# ---------------- sheet / layout constants (also stated in the system prompt) ----------------
SHEETS = {"A4": (297.0, 210.0), "A3": (420.0, 297.0)}
MARGIN = 15.0      # mm free border on all sides
TITLE_H = 45.0     # mm reserved at the bottom for the title block
GAP = 25.0         # mm between views
DEFAULT_PAPER = "A3"
DEFAULT_PROJECTION = "first"   # first-angle is the Indian / ISO default

MATERIALS = ["Mild steel", "Aluminium 6061", "Stainless steel 304", "Brass", "Cast iron"]

SYSTEM_TEMPLATE = """You are a CAD agent driving FreeCAD. Given a part description, reply with ONLY a JSON object {{"calls":[{{"tool":NAME,"args":{{...}}}}, ...]}} using these tools:
{tools}

Rules:
- Units mm, Z up. Plates/brackets: length along X, width along Y, thickness/height along Z, corner at the origin. Round parts: axis along Z, base centre at the origin (shafts start at z=0, flanges are centred on x=0,y=0).
- Order: new_part, solids, fillet_vertical_edges (if any), holes, finish_part, create_drawing, set_title_block (only if a title is requested), add_view x3 (front, top, right), export_drawing.
- Drawing defaults when not stated: paper A3, first-angle projection, largest standard scale that fits.
- Standard scales (largest to smallest): 5:1, 2:1, 1:1, 1:2, 1:5, 1:10. Sheet margin 15 mm, bottom 45 mm reserved for the title block, 25 mm gap between views.
- View sizes: front = X by Z, top = X by Y, right = Y by Z (times the scale). Views are centred in the free area. First angle: top view below the front view, right view to the LEFT of the front view. Third angle: top above, right view to the RIGHT."""


def system_prompt():
    return SYSTEM_TEMPLATE.format(tools=render_tool_signatures())


# ---------------- helpers ----------------
def num(x, nd=2):
    x = round(float(x), nd)
    return int(x) if x == int(x) else x


def fmt(x):
    return str(num(x))


def call(tool, **args):
    return {"tool": tool, "args": args}


def hole_area(d):
    return math.pi / 4.0 * d * d


# ---------------- part families ----------------
def gen_plate(rng):
    for _ in range(500):
        w = rng.choice(range(40, 301, 5))
        d = rng.choice(range(30, 201, 5))
        t = rng.choice([3, 4, 5, 6, 8, 10, 12, 15, 20, 25])
        hd = rng.choice([4.5, 5.5, 6.6, 9, 11, 13.5])
        e = rng.choice([8, 10, 12, 15, 20, 25])
        if e - hd / 2 < 3 or w < 2 * e + 3 * hd or d < 2 * e + 3 * hd:
            continue
        r = 0
        if rng.random() < 0.5:
            opts = [x for x in (3, 5, 8, 10, 12) if x <= e - hd / 2 - 1]
            if opts:
                r = rng.choice(opts)
        cd = 0
        if rng.random() < 0.5:
            c = round(min(w, d) * rng.uniform(0.2, 0.4) * 2) / 2
            dist = math.hypot(w / 2 - e, d / 2 - e)
            if c >= 4 and c / 2 + hd / 2 + 3 < dist and c / 2 < min(w, d) / 2 - 3:
                cd = c
        calls = [call("new_part", name="plate"), call("add_box", width=num(w), depth=num(d), height=num(t))]
        if r:
            calls.append(call("fillet_vertical_edges", radius=num(r)))
        for (u, v) in [(e, e), (w - e, e), (e, d - e), (w - e, d - e)]:
            calls.append(call("add_hole", axis="Z", u=num(u), v=num(v), diameter=num(hd)))
        if cd:
            calls.append(call("add_hole", axis="Z", u=num(w / 2), v=num(d / 2), diameter=num(cd)))
        calls.append(call("finish_part"))
        vol = w * d * t - 4 * hole_area(hd) * t - (hole_area(cd) * t if cd else 0)
        if r:
            vol -= 4 * (1 - math.pi / 4) * r * r * t
        desc = (f"a rectangular mounting plate {fmt(w)} x {fmt(d)} mm and {fmt(t)} mm thick, "
                f"with four {fmt(hd)} mm holes {fmt(e)} mm in from each edge")
        if cd:
            desc += f", a {fmt(cd)} mm hole in the centre"
        if r:
            desc += f" and {fmt(r)} mm radius on the four corners"
        return dict(family="plate", title="Mounting plate", desc=desc, calls=calls,
                    bbox=(w, d, t), bbox_min=(0, 0, 0), volume=vol)
    raise RuntimeError("plate generation failed")


def gen_flange(rng):
    for _ in range(500):
        D = rng.choice(range(50, 251, 10))
        t = rng.choice([6, 8, 10, 12, 15, 20, 25, 30])
        d0 = round(D * rng.uniform(0.15, 0.4) / 2) * 2
        n = rng.choice([3, 4, 6, 8])
        hd = rng.choice([5.5, 6.6, 9, 11, 13.5, 17.5])
        if hd > D * 0.12 or d0 < 6:
            continue
        lo = 2 * (d0 / 2 + hd / 2 + 4)
        hi = 2 * (D / 2 - hd / 2 - 4)
        if hi <= lo:
            continue
        pcd = round(rng.uniform(lo, hi) / 2.5) * 2.5
        if not (lo <= pcd <= hi) or pcd * math.sin(math.pi / n) <= hd + 3:
            continue
        start = rng.choice([0, 0, 0, 45]) if n == 4 else 0
        calls = [call("new_part", name="flange"),
                 call("add_cylinder", radius=num(D / 2), height=num(t)),
                 call("add_hole", axis="Z", u=0, v=0, diameter=num(d0))]
        hc = dict(cx=0, cy=0, pcd=num(pcd), count=n, diameter=num(hd))
        if start:
            hc["start_angle"] = start
        calls.append(call("add_hole_circular", **hc))
        calls.append(call("finish_part"))
        vol = hole_area(D) * t - hole_area(d0) * t - n * hole_area(hd) * t
        desc = (f"a circular flange {fmt(D)} mm outside diameter and {fmt(t)} mm thick with a {fmt(d0)} mm centre bore "
                f"and {n} holes of {fmt(hd)} mm diameter on a {fmt(pcd)} mm pitch circle")
        if start:
            desc += f", the first hole {start} degrees from the X axis"
        return dict(family="flange", title="Flange", desc=desc, calls=calls,
                    bbox=(D, D, t), bbox_min=(-D / 2, -D / 2, 0), volume=vol)
    raise RuntimeError("flange generation failed")


def gen_shaft(rng):
    for _ in range(500):
        k = rng.choice([2, 3, 3, 4])
        dias = [rng.choice(range(8, 81, 2)) for _ in range(k)]
        if any(abs(dias[i] - dias[i + 1]) < 4 for i in range(k - 1)):
            continue
        lens = [rng.choice(range(10, 81, 5)) for _ in range(k)]
        calls = [call("new_part", name="shaft")]
        z, vol = 0, 0.0
        for d, L in zip(dias, lens):
            calls.append(call("add_cylinder", radius=num(d / 2), height=num(L), x=0, y=0, z=num(z)))
            z += L
            vol += hole_area(d) * L
        calls.append(call("finish_part"))
        secs = "; ".join(f"dia {d} x {L} long" for d, L in zip(dias, lens))
        desc = f"a stepped round shaft standing along Z with {k} sections from the bottom: {secs}"
        dm = max(dias)
        return dict(family="shaft", title="Stepped shaft", desc=desc, calls=calls,
                    bbox=(dm, dm, sum(lens)), bbox_min=(-dm / 2, -dm / 2, 0), volume=vol)
    raise RuntimeError("shaft generation failed")


def gen_bracket(rng):
    for _ in range(500):
        w = rng.choice(range(40, 201, 5))
        d = rng.choice(range(40, 121, 5))
        t1 = rng.choice([4, 5, 6, 8, 10, 12])
        t2 = rng.choice([4, 5, 6, 8, 10, 12])
        h = rng.choice(range(30, 121, 5))
        hd = rng.choice([5.5, 6.6, 9, 11])
        hd2 = rng.choice([5.5, 6.6, 9, 11])
        e = rng.choice([10, 12, 15, 20, 25])
        f = rng.choice([10, 12, 15, 20, 25])   # base hole distance from the front edge (y = d)
        g = rng.choice([10, 12, 15, 20, 25])   # wall hole distance below the top edge (z = h)
        if w - 2 * e <= max(hd, hd2) + 4 or e - max(hd, hd2) / 2 < 3:
            continue
        yb, zb = d - f, h - g
        if yb - hd / 2 <= t2 + 2 or yb + hd / 2 >= d - 2:
            continue
        if zb - hd2 / 2 <= t1 + 2 or zb + hd2 / 2 >= h - 2:
            continue
        calls = [call("new_part", name="bracket"),
                 call("add_box", width=num(w), depth=num(d), height=num(t1)),
                 call("add_box", width=num(w), depth=num(t2), height=num(h))]
        for x in (e, w - e):
            calls.append(call("add_hole", axis="Z", u=num(x), v=num(yb), diameter=num(hd)))
        for x in (e, w - e):
            calls.append(call("add_hole", axis="Y", u=num(x), v=num(zb), diameter=num(hd2)))
        calls.append(call("finish_part"))
        vol = (w * d * t1 + w * t2 * h - w * t2 * t1
               - 2 * hole_area(hd) * t1 - 2 * hole_area(hd2) * t2)
        desc = (f"an L-bracket: base {fmt(w)} x {fmt(d)} mm and {fmt(t1)} mm thick, with a vertical wall along the back edge "
                f"(y=0) that is {fmt(t2)} mm thick and {fmt(h)} mm tall overall. Two {fmt(hd)} mm holes in the base, "
                f"{fmt(e)} mm in from the left and right sides and {fmt(f)} mm from the front edge. Two {fmt(hd2)} mm holes "
                f"through the wall, also {fmt(e)} mm from the sides and {fmt(g)} mm below the top edge")
        return dict(family="bracket", title="L-bracket", desc=desc, calls=calls,
                    bbox=(w, d, h), bbox_min=(0, 0, 0), volume=vol)
    raise RuntimeError("bracket generation failed")


FAMILIES = {"plate": gen_plate, "flange": gen_flange, "shaft": gen_shaft, "bracket": gen_bracket}


# ---------------- drawing layout ----------------
def fit_scales(dx, dy, dz, paper):
    """Standard scales (largest first) for which the 3-view layout fits the usable sheet area."""
    sw, sh = SHEETS[paper]
    aw, ah = sw - 2 * MARGIN, sh - MARGIN - TITLE_H
    out = []
    for label in SCALES:
        s = SCALE_VALUES[label]
        W, H = (dx + dy) * s + GAP, (dy + dz) * s + GAP
        if W <= aw and H <= ah:
            out.append(label)
    return out


def layout(dx, dy, dz, paper, projection, scale_label):
    sw, sh = SHEETS[paper]
    s = SCALE_VALUES[scale_label]
    W, H = (dx + dy) * s + GAP, (dy + dz) * s + GAP
    x0 = MARGIN + (sw - 2 * MARGIN - W) / 2
    y0 = TITLE_H + (sh - MARGIN - TITLE_H - H) / 2
    if projection == "first":
        fx, fy = x0 + dy * s + GAP + dx * s / 2, y0 + dy * s + GAP + dz * s / 2
        top = (fx, y0 + dy * s / 2)
        right = (x0 + dy * s / 2, fy)
    else:
        fx, fy = x0 + dx * s / 2, y0 + dz * s / 2
        top = (fx, y0 + dz * s + GAP + dy * s / 2)
        right = (x0 + dx * s + GAP + dy * s / 2, fy)
    r1 = lambda p_: (round(p_[0], 1), round(p_[1], 1))
    return {"front": r1((fx, fy)), "top": r1(top), "right": r1(right)}


# ---------------- row builder ----------------
def build_row(rng, idx, sys_prompt):
    fam = rng.choices(list(FAMILIES), weights=[3, 3, 2, 3])[0]
    part = FAMILIES[fam](rng)
    dx, dy, dz = part["bbox"]

    # drawing request (what is stated vs defaulted)
    state_paper = rng.random() < 0.6
    paper = rng.choice(["A3", "A4"]) if state_paper else DEFAULT_PAPER
    if not fit_scales(dx, dy, dz, paper):
        paper, state_paper = "A3", True
    fits = fit_scales(dx, dy, dz, paper)
    state_proj = rng.random() < 0.7
    projection = rng.choices(["first", "third"], weights=[0.7, 0.3])[0] if state_proj else DEFAULT_PROJECTION
    state_scale = rng.random() < 0.4
    scale = rng.choice(fits) if state_scale else fits[0]
    want_title = rng.random() < 0.5
    material = rng.choice(MATERIALS) if (want_title and rng.random() < 0.6) else ""

    pos = layout(dx, dy, dz, paper, projection, scale)
    draw_calls = [call("create_drawing", paper=paper, projection=projection, scale=scale)]
    if want_title:
        args = {"title": part["title"]}
        if material:
            args["material"] = material
        draw_calls.append(call("set_title_block", **args))
    for v in ("front", "top", "right"):
        draw_calls.append(call("add_view", direction=v, x=pos[v][0], y=pos[v][1]))
    draw_calls.append(call("export_drawing"))

    calls = part["calls"] + draw_calls
    errs = validate_trace(calls)
    if errs:
        raise RuntimeError(f"generated an invalid trace: {errs}")

    # natural-language request
    lead = rng.choice(["Design", "Create", "Model", "Make", "Build", "Please design"])
    text = f"{lead} {part['desc']}."
    if want_title:
        text += f" Title the drawing '{part['title']}'"
        text += f" and note the material as {material}." if material else "."
    draw = rng.choice(["Then produce a drawing with front, top and right-side views",
                       "Also generate the 2D drawing with front, top and right views",
                       "After that, make an engineering drawing showing front, top and right-side views"])
    if state_proj:
        draw = draw.replace("drawing", f"{projection}-angle drawing", 1)
    if state_paper:
        draw += f" on {paper}"
    if state_scale:
        draw += f" at scale {scale}"
    text += " " + draw + "."

    completion = json.dumps({"calls": calls}, separators=(",", ":"))
    meta = dict(
        family=fam,
        expected=dict(volume_mm3=round(part["volume"], 3),
                      bbox_lengths=[round(v, 3) for v in part["bbox"]],
                      bbox_min=[round(v, 3) for v in part["bbox_min"]]),
        drawing=dict(paper=paper, projection=projection, scale=scale, views=pos),
    )
    return {
        "id": f"{fam}-{idx:06d}",
        "prompt": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": text}],
        "completion": [{"role": "assistant", "content": completion}],
        "meta": meta,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    sysp = system_prompt()
    rows, seen = [], set()
    i = 0
    while len(rows) < a.n:
        row = build_row(rng, i, sysp)
        i += 1
        key = row["prompt"][1]["content"]
        if key in seen:      # drop exact duplicate requests
            continue
        seen.add(key)
        rows.append(row)

    os.makedirs(a.out, exist_ok=True)
    splits = {"test": rows[:a.test], "val": rows[a.test:a.test + a.val], "train": rows[a.test + a.val:]}
    for name, rs in splits.items():
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "system_prompt.txt"), "w") as f:
        f.write(sysp)
    counts = {k: len(v) for k, v in splits.items()}
    print("wrote", counts, "to", a.out)


if __name__ == "__main__":
    main()
