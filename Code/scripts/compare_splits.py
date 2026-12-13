"""Compare the three split methods (gap, midpoint, chain) after training one student per fold.

Per fold, on that fold's val crops (real positives + ALL negative-track crops of the val group):
  - crop score = the student's highest box score on the crop (0 if none);
  - AP (threshold-free, crop level) and the best F1;
  - t_own = lowest t in 0.05..0.95 with precision >= 0.95 and >= MIN_PRED predicted positives
    (fallback: the t with the highest precision, flagged);
  - headline = precision / recall / FP rate at the OTHER fold's threshold (cross-applied, P4 step 2);
  - localisation: share of val positives whose top box has IoU >= 0.3 with the pseudo-label;
  - mAP50 = Ultralytics' best-epoch value from results.csv.
Writes runs/student/compare_splits.json and .md.

MIN_PRED is 5 here, not the plan's 20: the chain split has only 18 val positives per fold.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.eval.fold_scoring import ap, at, best_map50, cross_threshold, fmt, fold_names, score_fold  # noqa: E402

METHODS = ["gap", "midpoint", "chain"]
GRID = [round(0.05 + 0.01 * i, 2) for i in range(91)]
TARGET = 0.95
MIN_PRED = 5


def choose(rows):
    sweep = [at(rows, t) for t in GRID]
    ok = [m for m in sweep if m["pred_pos"] >= MIN_PRED and m["precision"] == m["precision"]
          and m["precision"] >= TARGET]
    if ok:
        return ok[0]["t"], False
    cand = [m for m in sweep if m["pred_pos"] >= 1 and m["precision"] == m["precision"]]
    if not cand:
        return GRID[-1], True
    best = max(cand, key=lambda m: (m["precision"], -m["t"]))
    return best["t"], True


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS + ["video"])
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    out = {}
    for m in args.methods:
        folds = fold_names(m)
        scored = {f: score_fold(m, f) for f in folds}
        if any(v is None for v in scored.values()):
            out[m] = {"error": "missing weights"}
            continue
        th = {f: choose(scored[f]) for f in folds}
        t_of = {f: th[f][0] for f in folds}
        res = {}
        for f in folds:
            t_x = cross_threshold(t_of, f)
            rows = scored[f]
            npos = sum(r["pos"] for r in rows)
            mp, ep = best_map50(m, f)
            res[f] = {
                "val_pos": npos, "val_neg": len(rows) - npos,
                "ap": ap(rows), "best_f1": max(at(rows, t)["f1"] for t in GRID),
                "t_own": th[f][0], "t_own_flagged": th[f][1], "own": at(rows, th[f][0]),
                "t_cross": t_x, "cross": at(rows, t_x),
                "loc_ok": sum(r["loc_ok"] for r in rows) / npos if npos else float("nan"),
                "map50_best": mp, "best_epoch": ep,
            }
        out[m] = res
    (REPO / "runs" / "student" / f"compare_splits{args.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["| method | fold | val pos/neg | AP | mAP50 | t_own | P/R own (optimistic) | t_cross | "
             "P/R cross (headline) | FP rate cross | loc ok |", "|" + "---|" * 11]
    for m, res in out.items():
        if "error" in res:
            lines.append(f"| {m} | - | {res['error']} |" + " |" * 8)
            continue
        for f, r in res.items():
            flag = "*" if r["t_own_flagged"] else ""
            lines.append(
                f"| {m} | {f} | {r['val_pos']}/{r['val_neg']} | {fmt(r['ap'])} | {fmt(r['map50_best'])} | "
                f"{r['t_own']}{flag} | {fmt(r['own']['precision'])}/{fmt(r['own']['recall'])} | {r['t_cross']} | "
                f"{fmt(r['cross']['precision'])}/{fmt(r['cross']['recall'])} | {fmt(r['cross']['fp_rate'])} | "
                f"{fmt(r['loc_ok'])} |")
    md = "\n".join(lines) + "\n\n* = no threshold reached precision 0.95 with >= 5 predicted positives.\n"
    (REPO / "runs" / "student" / f"compare_splits{args.tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
