"""P6 step 3-4 and 7: evaluation tables in outputs/eval/.

  A. AI-audited crops (outputs/eval/audit/audit_template.csv, ai_verdict): precision (95% Wilson CI), n
  B. Human-checked crops (human_verdict): precision (95% Wilson CI), miss rate among predicted negatives,
     and AI vs human agreement. Recall/F1 are not reported for A or B: the sample is stratified.
  C. Held-out pseudo-label agreement, and the ablation (a) single threshold, (b) + hysteresis,
     (c) + gap fill, on the held-out val crops at the cross-applied thresholds
  D. Structural: anchor frames must be positive; multi-staff diagnostic (reported, not counted)
  E. xy jitter per staff track (consecutive frames)
  G. Robustness table (from scripts/robustness.py)
  H. Failure gallery (disagreements with the human verdicts, or the AI-audited ones before the human check)
  Headline: outputs/eval/headline.md
Usage: .\\.venv\\Scripts\\python.exe scripts\\evaluate.py --video PATH
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.decision.assemble import visibility  # noqa: E402
from src.eval.metrics import frame_metrics  # noqa: E402

EVAL = REPO / "outputs" / "eval"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def anchor_txt(s: dict) -> str:
    return ', '.join('frame %d: %s' % (c['frame'], c['staff_present_pred']) for c in s['anchor_checks'])


def fmt(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def audit_metrics(rows: list[dict], verdict_col: str) -> dict:
    """Crop level. Unsure verdicts are left out of the truth. Predicted = visible_pred."""
    pred, truth = {}, {}
    for r in rows:
        v = r[verdict_col]
        if v not in ("visible", "not_visible"):
            continue
        pred[int(r["audit_id"])] = r["visible_pred"] == "1"
        truth[int(r["audit_id"])] = v == "visible"
    m = frame_metrics(pred, truth)
    lo, hi = wilson(m["tp"], m["tp"] + m["fp"])
    m.update({"n": len(pred), "unsure": sum(1 for r in rows if r[verdict_col] == "unsure"),
              "prec_ci": (lo, hi)})
    return m


def held_out_ablation(cfg: dict, th: dict) -> list[dict]:
    from src.eval import fold_scoring as FS
    d = cfg["decision"]
    out = []
    # cross-applied: fold A model at t_B, fold B model at t_A (fractions from choose_hysteresis)
    res = json.loads((REPO / "runs" / "hysteresis.json").read_text(encoding="utf-8"))
    for fold, t_high, frac in (("foldA", th["t_B"], res["cross"]["foldA"]["fraction"]),
                               ("foldB", th["t_A"], res["cross"]["foldB"]["fraction"])):
        by_track = FS.score_val(FS.FOLD_MODELS[fold], fold)
        t_low = frac * t_high
        truth = {tid * 1_000_000 + f: pos for tid, lst in by_track.items() for f, _, pos in lst}
        scores = {tid * 1_000_000 + f: s for tid, lst in by_track.items() for f, s, _ in lst}
        single = {k: s >= t_high for k, s in scores.items()}
        obs = {tid: [(f, (0, 0, 0, 0), s) for f, s, _ in lst] for tid, lst in by_track.items()}
        for name, gap in (("b_hysteresis_no_gap", 0), ("c_full_with_gap_fill", d["max_gap"])):
            vis = visibility(obs, t_high, t_low, d["link_window"], gap)
            pred = {tid * 1_000_000 + f: bool(vis[tid][f]) for tid, lst in by_track.items() for f, _, _ in lst}
            out.append({"fold": fold, "variant": name, "t_high": t_high, "t_low": round(t_low, 4),
                        **frame_metrics(pred, truth)})
        out.append({"fold": fold, "variant": "a_single_threshold", "t_high": t_high, "t_low": None,
                    **frame_metrics(single, truth)})
    return out


def structural(run_dir: Path) -> dict:
    anchors = json.loads((REPO / "data" / "anchors" / "anchors.json").read_text(encoding="utf-8"))["anchors"]
    frame_flags = {}
    with (run_dir / "frame_summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            frame_flags[int(r["frame"])] = r["staff_present"] == "1"
    checks = []
    for a in anchors:
        fr = a["frame"]
        checks.append({"frame": fr, "anchor_track_id": a.get("anchor_track_id"),
                       "staff_present_pred": frame_flags.get(fr, False)})
    frame_rows = list(csv.DictReader((run_dir / "frame_summary.csv").open(encoding="utf-8")))
    multi = [int(r["frame"]) for r in frame_rows if int(r["staff_count"]) >= 2]
    return {"anchor_checks": checks, "anchors_positive": sum(c["staff_present_pred"] for c in checks),
            "anchors_total": len(checks), "frames_2plus": multi}


def xy_jitter(run_dir: Path) -> dict:
    tracks: dict = {}
    with (run_dir / "frames.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["staff_present"] == "1":
                tracks.setdefault(r["track_id"], {})[int(r["frame"])] = (float(r["x"]), float(r["y"]))
    out = {}
    for tid, pts in tracks.items():
        steps = [math.hypot(pts[f][0] - pts[f - 1][0], pts[f][1] - pts[f - 1][1])
                 for f in sorted(pts) if f - 1 in pts]
        if steps:
            steps.sort()
            out[tid] = {"n_steps": len(steps), "median_px": steps[len(steps) // 2], "p90_px": steps[int(0.9 * (len(steps) - 1))]}
    return out


def failure_gallery(rows: list[dict], video: Path, out_dir: Path, limit: int = 12) -> list[dict]:
    from src.eval.audit import crop_cell
    persons = {}
    with (REPO / "outputs" / "sample_gpu" / "person_rows.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            persons[(int(r["frame"]), int(r["track_id"]))] = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
    # human verdicts when the human check is done, else the AI-audited verdicts
    col = "human_verdict" if any(r["human_verdict"] for r in rows) else "ai_verdict"
    cases = []
    for r in rows:
        pv, av = r["visible_pred"] == "1", r[col]
        if av == "not_visible" and pv:
            cases.append((r, "false positive: predicted visible, no tag seen"))
        elif av == "visible" and not pv:
            cases.append((r, "false negative: predicted not visible, tag seen"))
    cases = cases[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    gallery = []
    cap = cv2.VideoCapture(str(video))
    for r, kind in cases:
        fr, tid = int(r["frame"]), int(r["track_id"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, frame = cap.read()
        if not ok:
            continue
        cell = crop_cell(frame, persons[(fr, tid)], cell_h=360, cell_w=240)
        name = f"case_{int(r['audit_id']):03d}_f{fr}_t{tid}.jpg"
        cv2.imwrite(str(out_dir / name), cell)
        gallery.append({"audit_id": r["audit_id"], "frame": fr, "track_id": tid, "stratum": r["stratum"],
                        "tag_score": r["tag_score"], "kind": kind, "image": name, "verdict_source": col})
    cap.release()
    return gallery


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    args = ap.parse_args()
    EVAL.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    th = json.loads((REPO / "runs" / "thresholds.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((EVAL / "audit" / "audit_template.csv").open(encoding="utf-8")))
    gpu_dir = REPO / "outputs" / "sample_gpu"
    dirs = {"gpu": gpu_dir}

    report = {}
    report["A_ai_audited"] = audit_metrics(rows, "ai_verdict")
    report["B_human_checked"] = audit_metrics(rows, "human_verdict")
    n_h = sum(1 for r in rows if r["human_verdict"])
    both = [r for r in rows if r["human_verdict"] and r["ai_verdict"]]
    report["B_ai_vs_human_agreement"] = (sum(r["ai_verdict"] == r["human_verdict"] for r in both) / len(both)
                                         if both else None)
    report["B_human_n"] = n_h
    report["C_held_out_ablation"] = held_out_ablation(cfg, th)
    for tag, d in dirs.items():
        report[f"D_structural_{tag}"] = structural(d)
    for tag, d in dirs.items():
        report[f"E_xy_jitter_{tag}"] = xy_jitter(d)
    gal = failure_gallery(rows, args.video, EVAL / "gallery")
    report["H_gallery"] = gal
    (EVAL / "evaluation.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    # tables
    L = ["# Evaluation tables", "", "Precision is the headline; recall next to it. AI-audited = an AI model's visual "
         "read of the grids (provisional, see progress/phase_6.md). Not ground truth.", ""]
    a = report["A_ai_audited"]
    L += ["## A. AI-audited crops (stratified sample, not a random sample)",
          "Recall and F1 are not estimated: the sample over-weights predicted positives and borderline crops.", "",
          "| precision (95% CI) | tp | fp | fn | tn | n decided | unsure left out |", "|---|---|---|---|---|---|---|",
          f"| {fmt(a['precision'])} ({fmt(a['prec_ci'][0])}-{fmt(a['prec_ci'][1])}) | "
          f"{a['tp']} | {a['fp']} | {a['fn']} | {a['tn']} | {a['n']} | {a['unsure']} |", ""]
    b = report["B_human_checked"]
    L += [f"## B. Human-checked sample (n = {n_h})",
          f"AI vs human agreement: {fmt(report['B_ai_vs_human_agreement'])}" if report["B_ai_vs_human_agreement"] is not None
          else "Human check not yet done (run scripts/human_check.py).", ""]
    if n_h:
        neg = [r for r in rows if r["stratum"] == "predicted_negative" and r["human_verdict"] in ("visible", "not_visible")]
        miss = sum(r["human_verdict"] == "visible" for r in neg)
        L += ["Recall and F1 are not estimated: the sample is stratified (same reason as A).", "",
              "| precision (95% CI) | tp | fp | fn | tn | n decided | unsure left out |", "|---|---|---|---|---|---|---|",
              f"| {fmt(b['precision'])} ({fmt(b['prec_ci'][0])}-{fmt(b['prec_ci'][1])}) | "
              f"{b['tp']} | {b['fp']} | {b['fn']} | {b['tn']} | {b['n']} | {b['unsure']} |", "",
              f"Misses among the random predicted-negative stratum: {miss} of {len(neg)} decided crops had a visible tag.", ""]
    L += ["## C. Held-out pseudo-label agreement and ablation (val crops, cross-applied thresholds)",
          "| fold | variant | t_high | t_low | precision | recall | F1 | tp | fp | fn |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["C_held_out_ablation"]:
        L.append(f"| {r['fold']} | {r['variant']} | {r['t_high']} | {r['t_low'] if r['t_low'] is not None else '-'} | "
                 f"{fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {r['tp']} | {r['fp']} | {r['fn']} |")
    L.append("")
    for tag in dirs:
        s = report[f"D_structural_{tag}"]
        L += [f"## D. Structural ({tag})",
              f"Anchor frames positive: {s['anchors_positive']} of {s['anchors_total']} "
              f"({anchor_txt(s)}). "
              f"Multi-staff frames (diagnostic, reported not counted): {len(s['frames_2plus'])}"
              + (f" at frames {s['frames_2plus']}" if s["frames_2plus"] else "") + "", ""]
    L += ["## E. xy jitter per staff track (consecutive frames, px)",
          "| profile | track | steps | median | p90 |", "|---|---|---|---|---|"]
    for tag in dirs:
        for tid, j in sorted(report[f"E_xy_jitter_{tag}"].items(), key=lambda kv: -kv[1]["n_steps"])[:10]:
            L.append(f"| {tag} | {tid} | {j['n_steps']} | {j['median_px']:.1f} | {j['p90_px']:.1f} |")
    L.append("")
    rob = REPO / "outputs" / "eval" / "robust" / "robustness.md"
    L += ["## G. Robustness (vs the original run of the same profile)"]
    L += [rob.read_text(encoding="utf-8") if rob.exists() else "Not run yet (scripts/robustness.py).", ""]
    src = gal[0]["verdict_source"].replace("_verdict", "") if gal else "human"
    L += [f"## H. Failure gallery (disagreements with the {src} verdicts)", "| audit id | frame | track | stratum | score | kind | image |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {g['audit_id']} | {g['frame']} | {g['track_id']} | {g['stratum']} | {g['tag_score']} | {g['kind']} | gallery/{g['image']} |"
          for g in gal]
    (EVAL / "evaluation.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    H = ["# Headline (precision first)", "", "| evidence | precision (95% CI) | recall | F1 | n | label |", "|---|---|---|---|---|---|",
         f"| AI-audited crops | {fmt(a['precision'])} ({fmt(a['prec_ci'][0])}-{fmt(a['prec_ci'][1])}) | n/a (not estimated from a stratified sample) | n/a | {a['n']} decided ({a['unsure']} unsure left out) | AI-audited, stratified |",
         f"| Human-checked crops | {(fmt(b['precision']) + ' (' + fmt(b['prec_ci'][0]) + '-' + fmt(b['prec_ci'][1]) + ')') if n_h else '-'} | n/a (stratified sample) | n/a | {b['n'] if n_h else 0} decided ({b['unsure'] if n_h else 0} unsure left out) | human-checked, stratified |",
         f"| Held-out pseudo-labels, fold A at t_B (full) | {fmt(report['C_held_out_ablation'][1]['precision'])} | {fmt(report['C_held_out_ablation'][1]['recall'])} | {fmt(report['C_held_out_ablation'][1]['f1'])} | {report['C_held_out_ablation'][1]['tp'] + report['C_held_out_ablation'][1]['fp'] + report['C_held_out_ablation'][1]['fn'] + report['C_held_out_ablation'][1]['tn']} | pseudo-labels (not ground truth) |",
         ""]
    (EVAL / "headline.md").write_text("\n".join(H) + "\n", encoding="utf-8")
    print("\n".join(H))


if __name__ == "__main__":
    main()
