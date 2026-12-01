"""Run many dataset rows through FreeCAD in ONE process (much faster than one process per row).

    ROWS=data/test.jsonl OUT=batch_out N=60 freecad.cmd freecad_batch.py

  ROWS  dataset file (train/val/test .jsonl)
  OUT   output dir; one sub-folder per row with trace.json, expect.json, model.step, drawing.dxf, report.json
  N     how many rows to run (default 50)
  STEP  take every STEP-th row (default 1); use e.g. STEP=7 to sample all families/papers/projections

Afterwards check the drawings:   .venv/bin/python check_dxf.py --batch batch_out
"""
import json
import os
import sys
import time

here = os.path.dirname(os.path.abspath(globals().get("__file__", "freecad_batch.py"))) or os.getcwd()
for p in (here, os.getcwd()):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.pop("TRACE", None)         # make sure freecad_run does not start single-trace mode on import
import freecad_run  # noqa: E402
from tools import validate_trace  # noqa: E402


def main():
    rows_path, out = os.environ["ROWS"], os.environ["OUT"]
    n, step = int(os.environ.get("N", 50)), int(os.environ.get("STEP", 1))
    rows = [json.loads(l) for l in open(rows_path)][::step][:n]
    os.makedirs(out, exist_ok=True)
    stats = {"passed": 0, "failed": 0}
    by_family, failures, warn_count = {}, [], {}
    t0 = time.time()
    for k, row in enumerate(rows):
        d = os.path.join(out, row["id"])
        os.makedirs(d, exist_ok=True)
        fam = row["meta"]["family"]
        json.dump(row["meta"]["expected"], open(os.path.join(d, "expect.json"), "w"))
        try:      # model outputs can be broken: classify instead of crashing
            calls = json.loads(row["completion"][0]["content"])["calls"]
            errs = validate_trace(calls)
        except Exception as ex:
            calls, errs = None, [f"not valid JSON/shape: {ex}"]
        if errs:
            by_family.setdefault(fam, [0, 0])
            by_family[fam][1] += 1
            stats["failed"] += 1
            stats["invalid_trace"] = stats.get("invalid_trace", 0) + 1
            failures.append((row["id"], "invalid trace: " + str(errs[0])[:120]))
            print(f"[{k + 1}/{len(rows)}] {row['id']} INVALID TRACE", flush=True)
            continue
        json.dump({"calls": calls}, open(os.path.join(d, "trace.json"), "w"))
        rep = freecad_run.run_trace(calls, d, row["meta"]["expected"], verbose=False)
        by_family.setdefault(fam, [0, 0])
        ok = rep["passed"]
        by_family[fam][0 if ok else 1] += 1
        stats["passed" if ok else "failed"] += 1
        for w in rep["warnings"]:
            key = w[:90]
            warn_count[key] = warn_count.get(key, 0) + 1
        if not ok:
            failures.append((row["id"], rep["error"].strip().splitlines()[-1] if rep["error"] else rep["checks"]))
        print(f"[{k + 1}/{len(rows)}] {row['id']} {'ok' if ok else 'FAIL'}", flush=True)
    print("\n==== BATCH SUMMARY ====")
    print(f"{stats['passed']} passed, {stats['failed']} failed in {time.time() - t0:.0f}s")
    print("per family (pass, fail):", by_family)
    for k, v in warn_count.items():
        print(f"warning x{v}: {k}")
    for f in failures[:10]:
        print("FAIL", f)


main()
