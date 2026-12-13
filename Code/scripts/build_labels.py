"""P3 steps 6-9: stitches, per-crop labels (K1), track classes, temporal check and propagation.

Inputs : data/tracks.csv, data/crops_png/crops_png_index.csv, runs/teachers/{yoloe,sam3,teacher_top}.csv, config.yaml
Outputs: data/labels/stitches.csv, stitch_diagnostic.csv, raw_labels.csv, track_classes.csv,
         labels.csv (final tiers), runs/labels/stats.json

Uses K1 consensus voting (src/autolabel/consensus.py).
Usage: .\\.venv\\Scripts\\python.exe scripts\\build_labels.py --video "D:\\3. Learning AI\\Specifications\\sample.mp4"
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.autolabel import labels as L  # noqa: E402
from src.autolabel import stitch as S  # noqa: E402
from src.autolabel import temporal as T  # noqa: E402
from src.autolabel import track_classes as C  # noqa: E402
from src.datapaths import add_video_name_arg, data_dir, labels_runs_dir, teachers_dir  # noqa: E402

CFG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
LAB = REPO / "data" / "labels"
RUNS = REPO / "runs" / "labels"
DATA = REPO / "data"
TEACH = REPO / "runs" / "teachers"


def read_png_index() -> dict[str, dict]:
    rows = list(csv.DictReader((DATA / "crops_png" / "crops_png_index.csv").open(encoding="utf-8")))
    return {f"{r['track_id']}_{r['frame']}": r for r in rows}


def crop_to_frame(box, idx: dict) -> tuple[float, float, float, float]:
    x0, y0, s = float(idx["crop_x0"]), float(idx["crop_y0"]), float(idx["scale"])
    return (x0 + box[0] / s, y0 + box[1] / s, x0 + box[2] / s, y0 + box[3] / s)


def person_frame(idx: dict) -> tuple[float, float, float, float]:
    return tuple(float(idx[k]) for k in ("person_x1", "person_y1", "person_x2", "person_y2"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    add_video_name_arg(ap)
    args = ap.parse_args()
    global LAB, RUNS, DATA, TEACH
    DATA = data_dir(args.video_name)
    LAB = DATA / "labels"
    RUNS = labels_runs_dir(args.video_name)
    TEACH = teachers_dir(args.video_name)
    LAB.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    stats: dict = {}

    cap = cv2.VideoCapture(str(args.video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    stats["frame_size"] = [W, H]

    # ---- step 7: stitches ----
    centres = S.load_centres(DATA / "tracks.csv")
    st_cfg = CFG["stitch"]
    stitches = S.find_stitches(centres, W, H, max_gap=st_cfg["max_gap_frames"],
                               velocity_frames=st_cfg["velocity_frames"], frac=st_cfg["tolerance_frac_diag"],
                               mode=st_cfg["tolerance_mode"], require_unique=st_cfg["require_unique"])
    S.write_stitches(stitches, LAB / "stitches.csv")
    diag = S.diagnostic(centres, W, H, [("fixed", 0.01), ("fixed", 0.02), ("fixed", 0.03), ("fixed", 0.05),
                                        ("per_frame", 0.01)], max_gap=st_cfg["max_gap_frames"],
                        velocity_frames=st_cfg["velocity_frames"])
    with (LAB / "stitch_diagnostic.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["mode", "frac", "stitches", "tol_at_gap0_px"])
        wr.writeheader()
        wr.writerows(diag)
    stats["stitches"] = len(stitches)
    stats["stitch_diagnostic"] = diag

    # ---- step 6: per-crop labels (needs K1) ----
    pidx = read_png_index()
    rows_by_crop = L.read_teacher_rows(TEACH / "yoloe.csv")
    for cid, rows in L.read_teacher_rows(TEACH / "sam3.csv").items():
        rows_by_crop.setdefault(cid, []).extend(rows)
    raw, lab_stats = L.run_labels(list(pidx), rows_by_crop, CFG)
    stats["labels"] = lab_stats
    with (LAB / "raw_labels.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(raw[0].keys()) if raw else ["crop_id"])
        wr.writeheader()
        wr.writerows(raw)
    raw_by_crop = {r["crop_id"]: r for r in raw}

    # ---- step 8: track classes ----
    frames = C.track_frames(DATA / "tracks.csv")
    chain_of = C.chains_from_stitches(stitches, list(frames))
    gold_by_track: dict[int, int] = defaultdict(int)
    for r in raw:
        if r["tier"] == "gold":
            gold_by_track[int(pidx[r["crop_id"]]["track_id"])] += 1
    crop_max: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    n_crops_by_track: dict[int, int] = defaultdict(int)
    for cid, r in pidx.items():
        t = int(r["track_id"])
        n_crops_by_track[t] += 1
    top = {r["crop_id"]: r for r in csv.DictReader((TEACH / "teacher_top.csv").open(encoding="utf-8"))}
    for cid, r in top.items():
        t = int(r["track_id"])
        crop_max[t][0] = max(crop_max[t][0], float(r["yoloe_top"]))
        crop_max[t][1] = max(crop_max[t][1], float(r["sam3_top"]))
    tc = CFG["negatives"]
    rows_tc = C.classify(frames, chain_of, dict(gold_by_track),
                         {t: tuple(v) for t, v in crop_max.items()},
                         tc["silent_yoloe_below"], tc["silent_sam3_below"])
    for r in rows_tc:
        r["n_crops"] = n_crops_by_track.get(r["track_id"], 0)
    with (LAB / "track_classes.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_tc[0].keys()))
        wr.writeheader()
        wr.writerows(rows_tc)
    frames_per_frame: dict[int, int] = defaultdict(int)
    staff_tracks = {int(r["track_id"]) for r in rows_tc if r["class"] == "staff"}
    for t in staff_tracks:
        for fr in frames.get(t, ()):
            frames_per_frame[fr] += 1
    stats["track_summary"] = C.summary(rows_tc, frames_per_frame)
    cls_of = {int(r["track_id"]): r["class"] for r in rows_tc}
    chain_staff = {r["chain_id"] for r in rows_tc if r["class"] == "staff"}

    # ---- step 9: temporal check and propagation, per staff chain ----
    win = CFG["temporal"]["window_frames"]
    shift = CFG["temporal"]["max_rel_shift"]
    span = CFG["temporal"]["propagate_max_span_frames"]
    low_y = CFG["teachers"]["yoloe"]["low_threshold"]
    low_s = CFG["teachers"]["sam3"]["low_threshold"]
    det_by_crop: dict[str, list[dict]] = defaultdict(list)
    for teacher, low in (("yoloe", low_y), ("sam3", low_s)):
        for r in csv.DictReader((TEACH / f"{teacher}.csv").open(encoding="utf-8")):
            if float(r["score"]) < low:
                continue
            ix = pidx[r["crop_id"]]
            fb = crop_to_frame((float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])), ix)
            det_by_crop[r["crop_id"]].append({"teacher": teacher, "box": fb, "frame": int(ix["frame"]),
                                              "rel": T.rel_centre(fb, person_frame(ix))})
    final: dict[str, dict] = {}
    chains: dict[int, list[str]] = defaultdict(list)
    for cid, ix in pidx.items():
        chains[chain_of[int(ix["track_id"])]].append(cid)
    for chain, cids in chains.items():
        if chain not in chain_staff:
            for cid in cids:
                cls = cls_of[int(pidx[cid]["track_id"])]
                rl = raw_by_crop.get(cid)
                if rl is not None and rl["tier"] in ("gold", "silver"):
                    tier = "silver_rejected"
                else:
                    tier = "negative" if cls == "negative" else "unknown"
                final[cid] = {"tier": tier, "box": None, "src": ""}
            continue
        golds, silvers = [], []
        for cid in cids:
            rl = raw_by_crop.get(cid)
            if rl is None:
                continue
            ix = pidx[cid]
            fb = crop_to_frame((rl["x1"], rl["y1"], rl["x2"], rl["y2"]), ix)
            item = {"crop_id": cid, "frame": int(ix["frame"]), "box": fb,
                    "rel": T.rel_centre(fb, person_frame(ix)), "teachers": rl["teachers"], "score": rl["score"]}
            (golds if rl["tier"] == "gold" else silvers if rl["tier"] == "silver" else []).append(item)
        T.mark_gold(golds, win, shift)
        kept = [g for g in golds if g["tier"] == "gold"]
        T.silver_status(silvers, kept, win, shift)
        for g in golds:
            final[g["crop_id"]] = {"tier": g["tier"], "box": g["box"], "src": g["teachers"]}
        for s in silvers:
            final[s["crop_id"]] = {"tier": s["tier"], "box": s["box"], "src": s["teachers"]}
        labelled = set(final)
        between = [{"crop_id": cid, "frame": int(pidx[cid]["frame"])} for cid in cids if cid not in labelled]
        dets = []
        for c in between:
            dets += [dict(d, crop_id=c["crop_id"]) for d in det_by_crop.get(c["crop_id"], [])]
        prop = T.propagate([dict(c, crop_id=c["crop_id"]) for c in between], kept, dets,
                           window_span=span, max_shift=shift)
        prop_frames = {p["frame"]: p for p in prop}
        for cid in cids:
            if cid in final:
                continue
            fr = int(pidx[cid]["frame"])
            if fr in prop_frames:
                p = prop_frames[fr]
                final[cid] = {"tier": "propagated", "box": p["box"], "src": p["teacher"]}
            else:
                final[cid] = {"tier": "staff_unlabelled", "box": None, "src": ""}

    # ---- write labels.csv ----
    out_rows = []
    for cid, ix in pidx.items():
        f_ = final.get(cid, {"tier": "unknown", "box": None, "src": ""})
        t = int(ix["track_id"])
        fbox = f_["box"]
        cbox = None
        if fbox is not None:
            s = float(ix["scale"])
            x0, y0 = float(ix["crop_x0"]), float(ix["crop_y0"])
            cbox = ((fbox[0] - x0) * s, (fbox[1] - y0) * s, (fbox[2] - x0) * s, (fbox[3] - y0) * s)
        out_rows.append({
            "crop_id": cid, "track_id": t, "chain_id": chain_of[t], "frame": int(ix["frame"]),
            "tier": f_["tier"],
            "x1": round(cbox[0], 2) if cbox else "", "y1": round(cbox[1], 2) if cbox else "",
            "x2": round(cbox[2], 2) if cbox else "", "y2": round(cbox[3], 2) if cbox else "",
            "fx1": round(fbox[0], 2) if fbox else "", "fy1": round(fbox[1], 2) if fbox else "",
            "fx2": round(fbox[2], 2) if fbox else "", "fy2": round(fbox[3], 2) if fbox else "",
            "score": (raw_by_crop[cid]["score"] if cid in raw_by_crop else ""),
            "teachers": f_["src"] if f_["tier"] in ("gold", "silver", "silver_rejected", "gold_conflict") else "",
            "source": ("teachers" if f_["tier"] in ("gold", "silver", "silver_rejected", "gold_conflict")
                       else "propagation" if f_["tier"] == "propagated" else ""),
        })
    with (LAB / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    tiers: dict[str, int] = defaultdict(int)
    for r in out_rows:
        tiers[r["tier"]] += 1
    stats["tiers"] = dict(tiers)
    (RUNS / "stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"tiers": dict(tiers), "stitches": len(stitches)}, indent=2))


if __name__ == "__main__":
    main()
