"""P5 step 3: choose t_low on validation (fraction of t_high), then write config.yaml decision.t_low.

For each fold: the fold's own model scores every val crop (real positives + all negative-track crops
of the val group). Crops are grouped per track in frame order and run through K2 with
t_high = that fold's threshold and t_low = fraction * t_high. The lowest fraction whose crop-level
precision (labelled crops only) stays >= precision_target is kept, per fold.
Cross-applied report: each fold at the threshold (and fraction) of the other folds (two folds: A at t_B with
fraction_B, B at t_A with fraction_A; more: the largest threshold and fraction of the others).
Final: fraction = max(fraction_A, fraction_B); t_low = fraction * t_final.

Usage: .\\.venv\\Scripts\\python.exe scripts\\choose_hysteresis.py [--split chain|video] [--no-write-config]
Writes runs/hysteresis.json and .md (--split video: runs/hysteresis_video.*, reading runs/thresholds_video.json).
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

from src.decision.assemble import visibility  # noqa: E402
from src.eval.fold_scoring import cross_threshold, fold_model, fold_names, score_val  # noqa: E402

CFG_PATH = REPO / "config.yaml"


def precision_recall(by_track: dict, t_high: float, t_low: float, cfg: dict) -> dict:
    d = cfg["decision"]
    obs = {tid: [(f, (0, 0, 0, 0), s) for f, s, _ in lst] for tid, lst in by_track.items()}
    vis = visibility(obs, t_high, t_low, d["link_window"], d["max_gap"])
    tp = fp = npos = 0
    for tid, lst in by_track.items():
        for f, _, pos in lst:
            npos += int(pos)
            if vis[tid][f]:
                tp += int(pos)
                fp += int(not pos)
    pred = tp + fp
    return {"t_high": t_high, "t_low": round(t_low, 4), "tp": tp, "fp": fp, "pred_pos": pred,
            "precision": tp / pred if pred else None, "recall": tp / npos if npos else None}


def choose(by_track: dict, t_high: float, cfg: dict) -> dict:
    sel = cfg["selection"]
    rows = []
    for frac in sel["t_low_fractions"]:
        r = precision_recall(by_track, t_high, frac * t_high, cfg)
        r["fraction"] = frac
        rows.append(r)
    ok = [r for r in rows if r["precision"] is not None and r["precision"] >= sel["precision_target"]]
    chosen = min(ok, key=lambda r: r["fraction"]) if ok else None
    return {"t_high": t_high, "grid": rows, "fraction": chosen["fraction"] if chosen else None}


def table(out: dict) -> str:
    lines = [f"# t_low on validation (precision target {out['precision_target']})", ""]
    for fold, res in out["own"].items():
        lines += [f"## {fold} at its own t_high = {res['t_high']}",
                  "| fraction | t_low | TP | FP | pred pos | precision | recall |", "|---|---|---|---|---|---|---|"]
        for r in res["grid"]:
            lines.append(f"| {r['fraction']} | {r['t_low']} | {r['tp']} | {r['fp']} | {r['pred_pos']} | "
                         f"{r['precision']:.3f} | {r['recall']:.3f} |" if r["precision"] is not None else
                         f"| {r['fraction']} | {r['t_low']} | {r['tp']} | {r['fp']} | 0 | - | - |")
        lines.append(f"chosen fraction: {res['fraction']}\n")
    lines += ["## Cross-applied", "| fold | t_high | fraction | t_low | precision | recall | TP | FP |",
              "|---|---|---|---|---|---|---|---|"]
    for fold, r in out["cross"].items():
        p = f"{r['precision']:.3f}" if r["precision"] is not None else "-"
        rc = f"{r['recall']:.3f}" if r["recall"] is not None else "-"
        lines.append(f"| {fold} | {r['t_high']} | {r['fraction']} | {r['t_low']} | {p} | {rc} | {r['tp']} | {r['fp']} |")
    lines += ["", f"Final fraction = max of the two = {out['final_fraction']}; "
                  f"t_low = {out['final_fraction']} x {out['t_final']} = {out['t_low']}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["chain", "video"], default="chain")
    ap.add_argument("--no-write-config", action="store_true")
    args = ap.parse_args()
    suffix = "" if args.split == "chain" else f"_{args.split}"
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    th = json.loads((REPO / "runs" / f"thresholds{suffix}.json").read_text(encoding="utf-8"))
    FOLDS = fold_names(args.split)
    t_of = th.get("t_by_fold") or {"foldA": th["t_A"], "foldB": th["t_B"]}

    scored = {f: score_val(fold_model(args.split, f), f, args.split) for f in FOLDS}
    own = {f: choose(scored[f], t_of[f], cfg) for f in FOLDS}
    if any(own[f]["fraction"] is None for f in FOLDS):
        sys.exit(f"no fraction meets the precision target on both folds: {own}")
    cross = {}
    for f in FOLDS:
        frac = max(own[o]["fraction"] for o in FOLDS if o != f)
        t_x = cross_threshold(t_of, f)
        r = precision_recall(scored[f], t_x, frac * t_x, cfg)
        r["fraction"] = frac
        cross[f] = r
    final_frac = max(own[f]["fraction"] for f in FOLDS)
    t_final = th["t_final"]
    t_low = round(final_frac * t_final, 4)
    out = {"precision_target": cfg["selection"]["precision_target"], "own": own, "cross": cross,
           "final_fraction": final_frac, "t_final": t_final, "t_low": t_low}
    (REPO / "runs" / f"hysteresis{suffix}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (REPO / "runs" / f"hysteresis{suffix}.md").write_text(table(out), encoding="utf-8")
    if not args.no_write_config:
        # Edit the one line in place: yaml.safe_dump would rewrite the whole file and drop its comments.
        text = CFG_PATH.read_text(encoding="utf-8")
        text, n = re.subn(r"t_low: (null|[0-9.]+),", f"t_low: {t_low},", text, count=1)
        if n != 1:
            sys.exit("could not find decision.t_low in config.yaml")
        CFG_PATH.write_text(text, encoding="utf-8")
    print(table(out))


if __name__ == "__main__":
    main()
