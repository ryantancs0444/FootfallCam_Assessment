"""P4 step 2-3: choose t_A and t_B on validation, cross-apply them, set t_final = max(t_A, t_B).

Per fold: real val positives + ALL negative-track crops of the val group (the chain dataset's val folders).
Lowest t in the grid with precision >= target and >= min_predicted_positives; else the highest-precision t (flagged).
Headline: each fold at the threshold chosen on the OTHER folds (two folds: A at t_B, B at t_A; more: the largest
of the others). Writes runs/thresholds.json (+ .md) and config.yaml decision.t_high.
--split video scores the video folds (one per video) and writes runs/thresholds_video.json instead, so the chain
result stays; t_A and t_B are only written when there are exactly two folds, t_by_fold always.

Usage: .\\.venv\\Scripts\\python.exe scripts\\choose_thresholds.py [--split chain|video] [--suffix-a ""] [--suffix-b ""] [--no-write-config]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.eval import fold_scoring as cs  # noqa: E402

CFG_PATH = REPO / "config.yaml"


def choose(rows, grid, target, min_pred):
    sweep = [cs.at(rows, t) for t in grid]
    ok = [m for m in sweep if m["pred_pos"] >= min_pred and m["precision"] == m["precision"]
          and m["precision"] >= target]
    if ok:
        return ok[0]["t"], False, sweep
    cand = [m for m in sweep if m["pred_pos"] >= 1 and m["precision"] == m["precision"]]
    best = max(cand, key=lambda m: (m["precision"], -m["t"])) if cand else {"t": grid[-1]}
    return best["t"], True, sweep


def evaluate(split: str, suffix: dict, cfg: dict) -> dict:
    """suffix: model-name suffix per fold, e.g. {"foldA": "_st", "foldB": ""} (missing folds: no suffix)."""
    folds = cs.fold_names(split)
    suffix = {f: suffix.get(f, "") for f in folds}
    sel = cfg["selection"]
    lo, hi, step = sel["threshold_grid"]
    grid = [round(lo + step * i, 2) for i in range(int(round((hi - lo) / step)) + 1)]
    scored = {f: cs.score_fold(split, f + suffix[f], data_fold=f) for f in folds}
    th = {f: choose(scored[f], grid, sel["precision_target"], sel["min_predicted_positives"]) for f in folds}
    out = {"split": split, "suffix": suffix, "precision_target": sel["precision_target"],
           "min_predicted_positives": sel["min_predicted_positives"], "folds": {}}
    t_of = {f: th[f][0] for f in folds}
    for f in folds:
        rows = scored[f]
        npos = sum(r["pos"] for r in rows)
        mp, ep = cs.best_map50(split, f + suffix[f])
        out["folds"][f] = {
            "model": f"{split}_{f}{suffix[f]}", "val_pos": npos, "val_neg": len(rows) - npos, "neg_to_pos": round((len(rows) - npos) / max(1, npos), 1),
            "ap": cs.ap(rows), "map50_best": mp, "best_epoch": ep,
            "t_own": th[f][0], "t_own_flagged": th[f][1], "own": cs.at(rows, th[f][0]),
            "t_cross": cs.cross_threshold(t_of, f), "cross": cs.at(rows, cs.cross_threshold(t_of, f)),
        }
    out["t_by_fold"] = t_of
    if len(folds) == 2:
        out["t_A"], out["t_B"] = t_of[folds[0]], t_of[folds[1]]
    out["t_final"] = max(t_of.values())
    out["flagged"] = [f for f in folds if th[f][1]]
    return out


def table(out: dict) -> str:
    f3 = cs.fmt
    lines = ["| fold | val pos/neg | AP | mAP50 | t_own | P/R/F1 at t_own (optimistic) | t_cross | "
             "**P**/R/F1 at t_cross (headline) | FP rate at t_cross |", "|" + "---|" * 9]
    for f, r in out["folds"].items():
        o, c = r["own"], r["cross"]
        lines.append(f"| {f} | {r['val_pos']}/{r['val_neg']} | {f3(r['ap'])} | {f3(r['map50_best'])} | "
                     f"{r['t_own']}{'*' if r['t_own_flagged'] else ''} | {f3(o['precision'])}/{f3(o['recall'])}/{f3(o['f1'])} | "
                     f"{r['t_cross']} | **{f3(c['precision'])}**/{f3(c['recall'])}/{f3(c['f1'])} | {f3(c['fp_rate'])} |")
    lines.append("")
    ts = ", ".join(f"t_{f[4:]} = {t}" for f, t in out["t_by_fold"].items())
    lines.append(f"{ts}, t_final = max = {out['t_final']}. "
                 f"* = no t reached precision {out['precision_target']} with >= {out['min_predicted_positives']} "
                 "predicted positives (highest-precision t used).")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["gap", "midpoint", "chain", "video"], default="chain")
    ap.add_argument("--suffix-a", default="", help="model suffix for fold A, e.g. _st (self-trained)")
    ap.add_argument("--suffix-b", default="", help="model suffix for fold B")
    ap.add_argument("--no-write-config", action="store_true")
    ap.add_argument("--out", help="default: thresholds (chain) or thresholds_<split>")
    args = ap.parse_args()
    args.out = args.out or ("thresholds" if args.split == "chain" else f"thresholds_{args.split}")
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    out = evaluate(args.split, {"foldA": args.suffix_a, "foldB": args.suffix_b}, cfg)  # suffixes: first two folds
    (REPO / "runs" / f"{args.out}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    md = table(out)
    (REPO / "runs" / f"{args.out}.md").write_text(md, encoding="utf-8")
    print(md)
    if not args.no_write_config:
        text = CFG_PATH.read_text(encoding="utf-8")
        new = re.sub(r"t_high: [^,}]+", f"t_high: {out['t_final']}", text, count=1)
        CFG_PATH.write_text(new, encoding="utf-8")
        print("config.yaml decision.t_high =", out["t_final"])


if __name__ == "__main__":
    main()
