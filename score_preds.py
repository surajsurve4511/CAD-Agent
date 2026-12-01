"""Offline scoring of model predictions (no FreeCAD needed).

    python score_preds.py preds.jsonl

Reports, overall and per family:
  json_ok        completion parses as {"calls":[...]}
  schema_ok      passes the tool schema and trace-order validation
  tools_match    same sequence of tool names as the gold trace
  args_exact     every call has exactly the gold arguments (tolerance 0.05 for numbers)
  layout_ok      the 3 add_view positions are within 1.5 mm of gold, and paper/projection/scale equal gold
A row can pass args_exact only if it also matches tools; FreeCAD execution (freecad_batch.py) is the final judge.
"""
import json
import sys
from collections import defaultdict

from tools import validate_trace


def close(a, b, tol=0.05):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= tol
    return a == b


def completion_text(value):
    """Extract generated text while treating malformed rows as ordinary bad predictions."""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return value[0].get("content") if isinstance(value[0].get("content"), str) else None
    return None


def score_row(pred_text, gold_text):
    res = dict(json_ok=False, schema_ok=False, tools_match=False, args_exact=False, layout_ok=False)
    if not isinstance(pred_text, str) or not isinstance(gold_text, str):
        return res
    try:
        gold_obj = json.loads(gold_text)
        pred_obj = json.loads(pred_text)
        gold = gold_obj.get("calls") if isinstance(gold_obj, dict) else None
        pred = pred_obj.get("calls") if isinstance(pred_obj, dict) else None
    except (ValueError, TypeError):
        return res
    res["json_ok"] = isinstance(pred, list)
    if not res["json_ok"] or not isinstance(gold, list):
        return res
    try:
        if validate_trace(pred):
            return res
        if validate_trace(gold):
            return res
    except (KeyError, TypeError, IndexError):
        return res
    res["schema_ok"] = True
    res["tools_match"] = [c["tool"] for c in pred] == [c["tool"] for c in gold]
    if res["tools_match"]:
        res["args_exact"] = all(
            set(p["args"]) == set(g["args"])
            and all(close(p["args"][k], g["args"][k]) for k in g["args"])
            for p, g in zip(pred, gold)
        )
    gd = next(c["args"] for c in gold if c["tool"] == "create_drawing")
    pd = next(c["args"] for c in pred if c["tool"] == "create_drawing")
    gv = {c["args"]["direction"]: (c["args"]["x"], c["args"]["y"]) for c in gold if c["tool"] == "add_view"}
    pv = {c["args"]["direction"]: (c["args"]["x"], c["args"]["y"]) for c in pred if c["tool"] == "add_view"}
    res["layout_ok"] = pd == gd and all(
        abs(pv[k][0] - gv[k][0]) < 1.5 and abs(pv[k][1] - gv[k][1]) < 1.5 for k in gv
    )
    return res


def main(path):
    tot, fam = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    n = defaultdict(int)
    for line in open(path):
        try:
            r = json.loads(line)
        except (ValueError, TypeError):
            r = {}
        gold = completion_text(r.get("gold")) or completion_text(r.get("completion"))
        pred = completion_text(r.get("completion"))
        s = score_row(pred, gold)
        meta = r.get("meta")
        f = meta.get("family", "unknown") if isinstance(meta, dict) else "unknown"
        n["all"] += 1
        n[f] += 1
        for k, v in s.items():
            tot["all"][k] += v
            fam[f][k] += v
    keys = ["json_ok", "schema_ok", "tools_match", "args_exact", "layout_ok"]
    print(f"{'':10s}{'n':>5s} " + " ".join(f"{k:>11s}" for k in keys))
    for name, d in [("ALL", tot["all"])] + sorted(fam.items()):
        c = n["all"] if name == "ALL" else n[name]
        print(f"{name:10s}{c:5d} " + " ".join(f"{100 * d[k] / c:10.1f}%" for k in keys))


if __name__ == "__main__":
    main(sys.argv[1])
