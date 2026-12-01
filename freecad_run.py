"""Execute a tool-call trace inside FreeCAD (headless) and report whether the result is right.

Run on YOUR machine (needs FreeCAD >= 0.21 with the TechDraw workbench):

    TRACE=trace.json OUT=out_dir [EXPECT=expect.json] FreeCADCmd freecad_run.py

  TRACE   JSON file: {"calls":[{"tool":..., "args":{...}}, ...]}   (a model completion or a dataset completion)
  OUT     output directory (created). Produces model.step, drawing.dxf, model.FCStd, report.json
  EXPECT  optional JSON with the dataset row's meta["expected"] -> adds pass/fail checks on volume and bbox

STATUS: written against the FreeCAD Python API but NOT run by the author (FreeCAD could not be installed in the
sandbox it was written in). Expect to fix small API/version issues on the first real run. The marked
"UNVERIFIED" spots are the likeliest ones.
"""
import glob
import json
import math
import os
import traceback

import FreeCAD as App
import Part

SHEETS = {"A4": (297.0, 210.0), "A3": (420.0, 297.0)}
SCALE_VALUES = {"5:1": 5.0, "2:1": 2.0, "1:1": 1.0, "1:2": 0.5, "1:5": 0.2, "1:10": 0.1}
# direction = vector from the object toward the viewer (TechDraw convention: front view is (0,-1,0))
VIEW_DIRS = {"front": (0, -1, 0), "top": (0, 0, 1), "right": (1, 0, 0)}
# direction in 3D that points to the RIGHT on the sheet. Must be set explicitly: for the right view the default
# (+X) is parallel to the view direction, which makes TechDraw fail with "failed to create projection CS".
VIEW_XDIRS = {"front": (1, 0, 0), "top": (1, 0, 0), "right": (0, 1, 0)}
TOL = 1e-3


class Session:
    def __init__(self, out_dir):
        self.out = out_dir
        self.doc = None
        self.shape = None
        self.obj = None
        self.page = None
        self.template = None
        self.paper = None
        self.scale = 1.0
        self.projection = "first"
        self.n_views = 0
        self.warnings = []
        self.info = {}

    # ---------- 3D ----------
    def new_part(self, name):
        self.doc = App.newDocument(name)

    def _merge(self, s):
        if self.shape is None:
            self.shape = s
        else:
            self.shape = self.shape.fuse(s).removeSplitter()

    def add_box(self, width, depth, height, x=0, y=0, z=0):
        self._merge(Part.makeBox(width, depth, height, App.Vector(x, y, z)))

    def add_cylinder(self, radius, height, x=0, y=0, z=0):
        self._merge(Part.makeCylinder(radius, height, App.Vector(x, y, z), App.Vector(0, 0, 1)))

    def fillet_vertical_edges(self, radius):
        bb = self.shape.BoundBox
        edges = []
        for e in self.shape.Edges:
            if e.Curve.TypeId != "Part::GeomLine":
                continue
            a, b = e.Vertexes[0].Point, e.Vertexes[1].Point
            if abs(a.x - b.x) < TOL and abs(a.y - b.y) < TOL and abs(a.z - b.z) > TOL:
                on_x = min(abs(a.x - bb.XMin), abs(a.x - bb.XMax)) < TOL
                on_y = min(abs(a.y - bb.YMin), abs(a.y - bb.YMax)) < TOL
                if on_x and on_y:      # outer corner edge, not a hole seam
                    edges.append(e)
        if not edges:
            raise RuntimeError("no outer vertical edges found to fillet")
        self.shape = self.shape.makeFillet(radius, edges)

    def _cut_cylinder(self, start, direction, length, diameter):
        cyl = Part.makeCylinder(diameter / 2.0, length, start, direction)
        self.shape = self.shape.cut(cyl)

    def add_hole(self, axis, u, v, diameter):
        bb = self.shape.BoundBox
        if axis == "Z":
            self._cut_cylinder(App.Vector(u, v, bb.ZMin - 1), App.Vector(0, 0, 1), bb.ZLength + 2, diameter)
        elif axis == "Y":
            self._cut_cylinder(App.Vector(u, bb.YMin - 1, v), App.Vector(0, 1, 0), bb.YLength + 2, diameter)
        elif axis == "X":
            self._cut_cylinder(App.Vector(bb.XMin - 1, u, v), App.Vector(1, 0, 0), bb.XLength + 2, diameter)
        else:
            raise ValueError("axis must be X, Y or Z")

    def add_hole_circular(self, cx, cy, pcd, count, diameter, start_angle=0):
        for k in range(count):
            a = math.radians(start_angle + 360.0 * k / count)
            self.add_hole("Z", cx + pcd / 2.0 * math.cos(a), cy + pcd / 2.0 * math.sin(a), diameter)

    def finish_part(self):
        self.shape = self.shape.removeSplitter()
        self.obj = self.doc.addObject("Part::Feature", "Part")
        self.obj.Shape = self.shape
        self.doc.recompute()
        bb = self.shape.BoundBox
        self.info.update(
            volume=self.shape.Volume,
            bbox_lengths=[bb.XLength, bb.YLength, bb.ZLength],
            bbox_min=[bb.XMin, bb.YMin, bb.ZMin],
            valid=bool(self.shape.isValid()),
            n_solids=len(self.shape.Solids),
        )
        self.shape.exportStep(os.path.join(self.out, "model.step"))

    # ---------- 2D (TechDraw) ----------
    def _find_template(self, paper):
        """Locate a TechDraw sheet template; fall back to a minimal built-in one.

        Search order: $TECHDRAW_TEMPLATES, FreeCAD resource dir, FreeCAD home path, common snap/apt paths.
        Preference: an ISO7200 title-block template, then a blank one, then anything.
        """
        roots = []
        if os.environ.get("TECHDRAW_TEMPLATES"):
            roots.append(os.environ["TECHDRAW_TEMPLATES"])
        for fn in (App.getResourceDir, App.getHomePath):
            try:
                roots.append(fn())
            except Exception:
                pass
        roots += ["/snap/freecad/current", "/usr/share/freecad", "/usr/lib/freecad"]
        seen, found, searched = set(), [], []
        direct = ("Mod/TechDraw/Templates", "share/Mod/TechDraw/Templates", "usr/Mod/TechDraw/Templates",
                  "share/freecad/Mod/TechDraw/Templates", "usr/share/freecad/Mod/TechDraw/Templates")
        for root in roots:                       # 1) fast: well-known locations only
            if not root or root in seen or not os.path.isdir(root):
                continue
            seen.add(root)
            searched.append(root)
            for sub in direct:
                found += glob.glob(os.path.join(root, sub, f"{paper}_Landscape*.svg"))
            if found:
                break
        if not found:                            # 2) slower: depth-limited walk that skips huge irrelevant folders
            skip = {"site-packages", "dist-packages", "locale", "icons", "doc", "man", "include", "qml",
                    "plugins", "python3", "gcc", "cmake", "pkgconfig", "perl", "perl5"}
            for root in searched:
                base = root.rstrip("/").count("/")
                for dp, dn, _ in os.walk(root):
                    if dp.count("/") - base >= 7:
                        dn[:] = []
                        continue
                    dn[:] = [d for d in dn if d not in skip]
                    if os.path.basename(dp) == "Templates" and os.path.basename(os.path.dirname(dp)) == "TechDraw":
                        found += glob.glob(os.path.join(dp, f"{paper}_Landscape*.svg"))
                if found:
                    break
        if found:
            found.sort(key=lambda p: ("iso7200" not in os.path.basename(p).lower(),
                                      "blank" not in os.path.basename(p).lower(), len(p)))
            return found[0]
        self.warnings.append(f"no TechDraw {paper} template found under {searched}; using built-in minimal template")
        return self._write_fallback_template(paper)

    def _write_fallback_template(self, paper):
        w, h = SHEETS[paper]
        tb_x, tb_y, tb_w, tb_h = w - 160, h - 40, 150, 30      # title block, bottom right (SVG y points down)
        svg = f'''<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:freecad="http://www.freecadweb.org/wiki/index.php?title=Svg_Namespace"
     width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}" version="1.1">
  <g id="drawing-template">
    <rect x="10" y="10" width="{w - 20}" height="{h - 20}" fill="none" stroke="#000000" stroke-width="0.7"/>
    <rect x="{tb_x}" y="{tb_y}" width="{tb_w}" height="{tb_h}" fill="none" stroke="#000000" stroke-width="0.5"/>
    <line x1="{tb_x}" y1="{tb_y + 15}" x2="{tb_x + tb_w}" y2="{tb_y + 15}" stroke="#000000" stroke-width="0.3"/>
    <text freecad:editable="Title" x="{tb_x + 3}" y="{tb_y + 10}" font-size="6" font-family="sans-serif">Title</text>
    <text freecad:editable="Material" x="{tb_x + 3}" y="{tb_y + 25}" font-size="5" font-family="sans-serif">Material</text>
  </g>
</svg>
'''
        path = os.path.join(self.out, f"fallback_{paper}_landscape.svg")
        with open(path, "w") as f:
            f.write(svg)
        return path

    def create_drawing(self, paper, projection, scale):
        import TechDraw  # noqa: F401  (registers the TechDraw object types)
        self.paper, self.projection, self.scale = paper, projection, SCALE_VALUES[scale]
        self.page = self.doc.addObject("TechDraw::DrawPage", "Page")
        self.template = self.doc.addObject("TechDraw::DrawSVGTemplate", "Template")
        tpl = self._find_template(paper)
        self.info["template"] = tpl
        self.template.Template = tpl
        self.page.Template = self.template
        try:   # enumeration labels differ between versions, so read them instead of guessing
            opts = list(self.page.getEnumerationsOfProperty("ProjectionType"))
            pick = [o for o in opts if projection in o.lower()]
            if pick:
                self.page.ProjectionType = pick[0]
                self.info["projection_type"] = pick[0]
            else:
                self.warnings.append(f"ProjectionType: no option containing '{projection}' in {opts}")
        except Exception as e:
            self.warnings.append(f"ProjectionType not set: {e}")
        self.doc.recompute()

    def set_title_block(self, title, material=""):
        # UNVERIFIED: EditableTexts is a list or a dict depending on version, key names depend on the template.
        try:
            et = self.template.EditableTexts
            if isinstance(et, dict):
                for k in list(et):
                    kl = k.lower()
                    if "title" in kl and "sub" not in kl:
                        et[k] = title
                    elif "material" in kl:
                        et[k] = material
                self.template.EditableTexts = et
            else:
                self.warnings.append("EditableTexts is not a dict in this version; title block not filled")
        except Exception as e:
            self.warnings.append(f"title block not filled: {e}")

    def add_view(self, direction, x, y):
        v = self.doc.addObject("TechDraw::DrawViewPart", f"View_{direction}")
        self.page.addView(v)
        v.Source = [self.obj]
        v.Direction = App.Vector(*VIEW_DIRS[direction])
        try:
            v.XDirection = App.Vector(*VIEW_XDIRS[direction])
        except Exception as e:
            self.warnings.append(f"XDirection not set for {direction} view: {e}")
        try:
            v.ScaleType = "Custom"
        except Exception:
            pass
        v.Scale = self.scale
        v.X, v.Y = x, y     # UNVERIFIED: X/Y are the view origin; check it coincides with the bbox centre
        try:
            v.HardHidden = True   # show hidden edges (dashed) for holes
        except Exception:
            pass
        self.doc.recompute()
        self.n_views += 1
        try:   # best effort: a failed projection usually leaves the object invalid
            ok = bool(v.isValid()) and "Invalid" not in list(v.State)
        except Exception:
            ok = True
        self.info.setdefault("views_valid", {})[direction] = ok
        if not ok:
            self.warnings.append(f"{direction} view is invalid after recompute")

    def export_drawing(self):
        import TechDraw
        self.doc.recompute()
        dxf = os.path.join(self.out, "drawing.dxf")
        TechDraw.writeDXFPage(self.page, dxf)   # UNVERIFIED: works headless in recent versions; PDF export needs the GUI
        self.info["dxf"] = dxf
        self.doc.saveAs(os.path.join(self.out, "model.FCStd"))


def checks(info, expect, n_views):
    res = {"single_valid_solid": bool(info.get("valid")) and info.get("n_solids") == 1,
           "three_views": n_views == 3 and all(info.get("views_valid", {}).values())}
    if expect:
        ev = expect["volume_mm3"]
        res["volume_within_1pct"] = abs(info["volume"] - ev) / ev < 0.01
        res["bbox_lengths_ok"] = all(abs(a - b) < 0.1 for a, b in zip(info["bbox_lengths"], expect["bbox_lengths"]))
        res["bbox_min_ok"] = all(abs(a - b) < 0.1 for a, b in zip(info["bbox_min"], expect["bbox_min"]))
    return res


def run_trace(calls, out, expect=None, verbose=True):
    """Execute one trace in a fresh FreeCAD document; write report.json into `out`; return the report dict."""
    os.makedirs(out, exist_ok=True)
    s = Session(out)
    report = {"ok": False, "error": None, "failed_call": None}
    try:
        for i, c in enumerate(calls):
            report["failed_call"] = i
            if verbose:
                print(f"[{i + 1}/{len(calls)}] {c['tool']}", flush=True)
            getattr(s, c["tool"])(**c["args"])
        report["failed_call"] = None
        report["ok"] = True
    except Exception:
        report["error"] = traceback.format_exc()
    report["info"] = s.info
    report["warnings"] = s.warnings
    report["checks"] = checks(s.info, expect, s.n_views) if s.info else {}
    report["passed"] = report["ok"] and all(report["checks"].values())
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    if s.doc is not None:
        try:
            App.closeDocument(s.doc.Name)
        except Exception:
            pass
    return report


def main():
    trace_path, out = os.environ["TRACE"], os.environ["OUT"]
    expect_path = os.environ.get("EXPECT")
    calls = json.load(open(trace_path))["calls"]
    expect = json.load(open(expect_path)) if expect_path else None
    report = run_trace(calls, out, expect)
    print(json.dumps({"passed": report["passed"], "ok": report["ok"], "checks": report["checks"],
                      "warnings": report["warnings"], "error": (report["error"] or "")[-400:]}, indent=2))


if os.environ.get("TRACE"):      # single-trace mode; freecad_batch.py imports this file without TRACE set
    main()
