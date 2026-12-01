"""Single source of truth for the 3D + 2D CAD agent tool schema (v0).

Used by:
  - generate_dataset.py  (to build and validate training traces)
  - validate_dataset.py  (to re-check every row)
  - freecad_run.py       (tool names/args mirror these; executor is separate because it runs inside FreeCAD)
  - your MCP server      (expose exactly these tools so the trained model's output maps 1:1 to MCP calls)

Conventions (also repeated in the system prompt the model is trained with):
  - Units: millimetres. Z is up. Part origin conventions are set per tool below.
  - A trace is {"calls": [{"tool": name, "args": {...}}, ...]}
"""
import json

PAPERS = ["A4", "A3"]
PROJECTIONS = ["first", "third"]
# Standard scales ordered from largest to smallest.
SCALES = ["5:1", "2:1", "1:1", "1:2", "1:5", "1:10"]
SCALE_VALUES = {"5:1": 5.0, "2:1": 2.0, "1:1": 1.0, "1:2": 0.5, "1:5": 0.2, "1:10": 0.1}
VIEWS = ["front", "top", "right"]


def p(name, typ, required=True, default=None, **constraints):
    d = {"name": name, "type": typ, "required": required}
    if not required:
        d["default"] = default
    d.update(constraints)
    return d


TOOLS = {
    # ---------------- 3D ----------------
    "new_part": {
        "doc": "start a new empty part",
        "params": [p("name", "str")],
    },
    "add_box": {
        "doc": "box spanning x..x+width, y..y+depth, z..z+height; fused with the existing solid if any",
        "params": [
            p("width", "number", min=0.1, max=2000),
            p("depth", "number", min=0.1, max=2000),
            p("height", "number", min=0.1, max=2000),
            p("x", "number", False, 0, min=-2000, max=2000),
            p("y", "number", False, 0, min=-2000, max=2000),
            p("z", "number", False, 0, min=-2000, max=2000),
        ],
    },
    "add_cylinder": {
        "doc": "vertical cylinder (axis along +Z) with base centre at (x,y,z); fused with the existing solid if any",
        "params": [
            p("radius", "number", min=0.1, max=1000),
            p("height", "number", min=0.1, max=2000),
            p("x", "number", False, 0, min=-2000, max=2000),
            p("y", "number", False, 0, min=-2000, max=2000),
            p("z", "number", False, 0, min=-2000, max=2000),
        ],
    },
    "fillet_vertical_edges": {
        "doc": "round the outer vertical (Z-parallel) corner edges of the body; call before any holes",
        "params": [p("radius", "number", min=0.1, max=100)],
    },
    "add_hole": {
        "doc": "through-all hole; axis Z -> (u,v)=(x,y); axis Y -> (u,v)=(x,z); axis X -> (u,v)=(y,z)",
        "params": [
            p("axis", "str", enum=["X", "Y", "Z"]),
            p("u", "number", min=-2000, max=2000),
            p("v", "number", min=-2000, max=2000),
            p("diameter", "number", min=0.5, max=500),
        ],
    },
    "add_hole_circular": {
        "doc": "through-all Z holes evenly spaced on a pitch circle centred at (cx,cy); angle measured from +X",
        "params": [
            p("cx", "number", min=-2000, max=2000),
            p("cy", "number", min=-2000, max=2000),
            p("pcd", "number", min=1, max=2000),
            p("count", "int", min=2, max=64),
            p("diameter", "number", min=0.5, max=500),
            p("start_angle", "number", False, 0, min=0, max=360),
        ],
    },
    "finish_part": {
        "doc": "finalise the solid and export STEP",
        "params": [],
    },
    # ---------------- 2D ----------------
    "create_drawing": {
        "doc": "new landscape drawing sheet (A4 297x210, A3 420x297 mm) for the finished part",
        "params": [
            p("paper", "str", enum=PAPERS),
            p("projection", "str", enum=PROJECTIONS),
            p("scale", "str", enum=SCALES),
        ],
    },
    "set_title_block": {
        "doc": "fill the title block",
        "params": [
            p("title", "str"),
            p("material", "str", False, ""),
        ],
    },
    "add_view": {
        "doc": "orthographic view; (x,y) = view centre in mm from the sheet's lower-left corner",
        "params": [
            p("direction", "str", enum=VIEWS),
            p("x", "number", min=0, max=1000),
            p("y", "number", min=0, max=1000),
        ],
    },
    "export_drawing": {
        "doc": "export the drawing as DXF and save the FreeCAD document",
        "params": [],
    },
}

# Operations grouped by phase, used by the trace validator.
SOLID_OPS = ("add_box", "add_cylinder")
CUT_OPS = ("add_hole", "add_hole_circular")
PHASE_3D = ("new_part",) + SOLID_OPS + ("fillet_vertical_edges",) + CUT_OPS
PHASE_2D = ("create_drawing", "set_title_block", "add_view", "export_drawing")


def render_tool_signatures():
    lines = []
    for name, t in TOOLS.items():
        args = []
        for prm in t["params"]:
            a = prm["name"]
            if "enum" in prm:
                a += ":" + "|".join(str(e) for e in prm["enum"])
            if not prm.get("required", True):
                d = prm["default"]
                a += "=" + (json.dumps(d) if isinstance(d, str) else str(d))
            args.append(a)
        lines.append(f"- {name}({', '.join(args)}): {t['doc']}")
    return "\n".join(lines)


def validate_call(call):
    if not isinstance(call, dict) or set(call.keys()) != {"tool", "args"}:
        return ["call must be an object with exactly the keys 'tool' and 'args'"]
    name, args = call["tool"], call["args"]
    spec = TOOLS.get(name)
    if spec is None:
        return [f"unknown tool '{name}'"]
    if not isinstance(args, dict):
        return [f"{name}: args must be an object"]
    errs = []
    known = {prm["name"]: prm for prm in spec["params"]}
    for k in args:
        if k not in known:
            errs.append(f"{name}: unknown arg '{k}'")
    for pn, prm in known.items():
        if pn not in args:
            if prm["required"]:
                errs.append(f"{name}: missing arg '{pn}'")
            continue
        v, t = args[pn], prm["type"]
        if t == "number":
            ok = isinstance(v, (int, float)) and not isinstance(v, bool)
        elif t == "int":
            ok = isinstance(v, int) and not isinstance(v, bool)
        else:
            ok = isinstance(v, str)
        if not ok:
            errs.append(f"{name}.{pn}: expected {t}, got {type(v).__name__}")
            continue
        if "enum" in prm and v not in prm["enum"]:
            errs.append(f"{name}.{pn}: '{v}' not in {prm['enum']}")
        if t in ("number", "int"):
            if "min" in prm and v < prm["min"]:
                errs.append(f"{name}.{pn}: {v} < min {prm['min']}")
            if "max" in prm and v > prm["max"]:
                errs.append(f"{name}.{pn}: {v} > max {prm['max']}")
    return errs


def validate_trace(calls):
    """Structural checks on the order and completeness of a trace. Returns a list of error strings."""
    if not isinstance(calls, list) or not calls:
        return ["trace must be a non-empty list of calls"]
    errs = []
    for i, c in enumerate(calls):
        errs += [f"call {i}: {e}" for e in validate_call(c)]
    if errs:
        return errs
    names = [c["tool"] for c in calls]

    for must_once in ("new_part", "finish_part", "create_drawing", "export_drawing"):
        if names.count(must_once) != 1:
            errs.append(f"'{must_once}' must appear exactly once (found {names.count(must_once)})")
    if errs:
        return errs
    if names[0] != "new_part":
        errs.append("first call must be new_part")
    if names[-1] != "export_drawing":
        errs.append("last call must be export_drawing")

    i_fin = names.index("finish_part")
    i_dwg = names.index("create_drawing")
    if i_fin > i_dwg:
        errs.append("finish_part must come before create_drawing")
    for i, n in enumerate(names):
        if n in PHASE_3D and i > i_fin:
            errs.append(f"call {i} ({n}) is a 3D op after finish_part")
        if n in ("set_title_block", "add_view") and i < i_dwg:
            errs.append(f"call {i} ({n}) before create_drawing")

    solids = [i for i, n in enumerate(names) if n in SOLID_OPS]
    if not solids:
        errs.append("no solid created (need add_box or add_cylinder)")
    else:
        if solids[0] != 1:
            errs.append("the first op after new_part must add a solid")
        first_cut = [i for i, n in enumerate(names) if n in CUT_OPS or n == "fillet_vertical_edges"]
        if first_cut and first_cut[0] < solids[0]:
            errs.append("a cut/fillet appears before any solid exists")
    fillets = [i for i, n in enumerate(names) if n == "fillet_vertical_edges"]
    cuts = [i for i, n in enumerate(names) if n in CUT_OPS]
    if fillets and cuts and min(cuts) < max(fillets):
        errs.append("fillet_vertical_edges must come before all holes")

    dirs = [c["args"]["direction"] for c in calls if c["tool"] == "add_view"]
    if sorted(dirs) != sorted(VIEWS):
        errs.append(f"views must be exactly {VIEWS}, got {dirs}")
    return errs


def tools_json():
    return json.dumps(TOOLS, indent=2)


if __name__ == "__main__":
    print(render_tool_signatures())
