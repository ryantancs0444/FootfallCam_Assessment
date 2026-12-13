"""P4 step 4: one round of self-training per fold (plan section 6, step 4).

build:    For each fold, using that fold's model and threshold (chain: fold A trains on group S, fold B on H; video:
          a fold trains on every video but its held-out one): a staff_unlabelled crop of the fold's TRAINING data
          becomes a new positive if the student's top box score >= the fold's threshold AND its relative centre is
          within max_rel_shift of a labelled crop (gold, silver, propagated) within +-3 frames on the same chain.
          Never from unknown or negative tracks.
          Writes data/dataset/<split>_st/<fold>/ = the fold dataset + the additions (train only).
evaluate: Keep a self-trained model only if, on that fold's val, precision at the CROSS-APPLIED threshold
          (two folds: A at t_B, B at t_A; no re-choosing) is still >= 0.95 and recall went up.

Usage (--split chain is the default; --split video reads runs/thresholds_video.json and writes *_video.json):
  .\\.venv\\Scripts\\python.exe scripts\\self_train.py build [--split video]
  (train runs/student/<split>_<fold>_st on data/dataset/<split>_st/<fold>/data.yaml)
  .\\.venv\\Scripts\\python.exe scripts\\self_train.py evaluate [--split video]
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.eval import fold_scoring as cs  # noqa: E402
from src.autolabel.temporal import rel_centre, rel_dist  # noqa: E402
from src.datapaths import data_dir  # noqa: E402

CFG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
TRAIN_GROUP = {"foldA": "S", "foldB": "H"}  # chain split only
POS = {"gold", "silver", "propagated"}


def read(p):
    return list(csv.DictReader(Path(p).open(newline="", encoding="utf-8")))


def thresholds(split):
    """(thresholds json, suffix, {fold: t}) for the split; the chain file has t_A and t_B."""
    suffix = "" if split == "chain" else f"_{split}"
    th = json.loads((REPO / "runs" / f"thresholds{suffix}.json").read_text(encoding="utf-8"))
    return th, suffix, th.get("t_by_fold") or {"foldA": th["t_A"], "foldB": th["t_B"]}


def train_videos(split, fold):
    """Videos whose crops a fold trains on, as (name or None for the original data/ layout, id prefix)."""
    if split == "chain":
        return [(None, "")]
    info = json.loads((REPO / "runs" / "dataset" / split / "split.json").read_text(encoding="utf-8"))
    return [(None if n == "sample" else n, f"{n}__") for n in info["folds"][fold]["train"]]


def build(split="chain"):
    th, suffix, t_fold = thresholds(split)
    groups = (json.loads((REPO / "runs" / "dataset" / "chain" / "split.json").read_text(encoding="utf-8"))["chains"]
              if split == "chain" else None)
    shift = CFG["temporal"]["max_rel_shift"]
    win = CFG["temporal"]["window_frames"]
    report = {}
    for fold in cs.fold_names(split):
        model = YOLO(str(REPO / "runs" / "student" / f"{split}_{fold}" / "weights" / "best.pt"))
        labelled = defaultdict(list)  # (prefix, chain) -> [(frame, rel)]
        cands = []                    # (prefix, label row, crops_png dir, png index row)
        for name, prefix in train_videos(split, fold):
            png = data_dir(name) / "crops_png"
            pidx = {f"{r['track_id']}_{r['frame']}": r for r in read(png / "crops_png_index.csv")}
            labels = read(data_dir(name) / "labels" / "labels.csv")
            for r in labels:
                if r["tier"] in POS and r["fx1"] != "":
                    ix = pidx[r["crop_id"]]
                    person = tuple(float(ix[k]) for k in ("person_x1", "person_y1", "person_x2", "person_y2"))
                    fb = tuple(float(r[k]) for k in ("fx1", "fy1", "fx2", "fy2"))
                    labelled[(prefix, r["chain_id"])].append((int(r["frame"]), rel_centre(fb, person)))
                if r["tier"] == "staff_unlabelled" and (
                        split != "chain" or groups.get(r["chain_id"], {}).get("group") == TRAIN_GROUP[fold]):
                    cands.append((prefix, r, png, pidx[r["crop_id"]]))
        added = []
        paths = [png / r["track_id"] / f"{r['frame']}.png" for _, r, png, _ in cands]
        for i in range(0, len(cands), 64):
            res = model.predict([str(p) for p in paths[i:i + 64]], imgsz=320, conf=0.01, device=0, verbose=False)
            for (prefix, r, png, ix), out in zip(cands[i:i + 64], res):
                if not len(out.boxes):
                    continue
                k = int(out.boxes.conf.argmax())
                score = float(out.boxes.conf[k])
                if score < t_fold[fold]:
                    continue
                cb = [float(v) for v in out.boxes.xyxy[k].tolist()]
                s, x0, y0 = float(ix["scale"]), float(ix["crop_x0"]), float(ix["crop_y0"])
                fb = (x0 + cb[0] / s, y0 + cb[1] / s, x0 + cb[2] / s, y0 + cb[3] / s)
                person = tuple(float(ix[k2]) for k2 in ("person_x1", "person_y1", "person_x2", "person_y2"))
                rel = rel_centre(fb, person)
                fr = int(r["frame"])
                if any(abs(f - fr) <= win and rel_dist(rr, rel) <= shift for f, rr in labelled[(prefix, r["chain_id"])]):
                    added.append({"crop_id": prefix + r["crop_id"], "src": png / r["track_id"] / f"{r['frame']}.png",
                                  "score": round(score, 4), "box": cb, "w": int(ix["out_w"]), "h": int(ix["out_h"])})
        src = REPO / "data" / "dataset" / split / fold
        dst = REPO / "data" / "dataset" / f"{split}_st" / fold
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.cache"))
        for a in added:
            name = f"st_{a['crop_id']}"
            shutil.copy2(a["src"], dst / "images" / "train" / f"{name}.png")
            (dst / "labels" / "train" / f"{name}.txt").write_text(cs_yolo(a["box"], a["w"], a["h"]) + "\n", encoding="utf-8")
        (dst / "data.yaml").write_text(
            f"path: {dst.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: tag\n", encoding="utf-8")
        report[fold] = {"threshold": t_fold[fold], "candidates": len(cands), "added": len(added),
                        "added_crops": [a["crop_id"] for a in added]}
        print(fold, report[fold]["candidates"], "candidates ->", len(added), "added")
    (REPO / "runs" / f"self_training_build{suffix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def cs_yolo(box, w, h):
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def evaluate(split="chain"):
    th, suffix, t_fold = thresholds(split)
    target = CFG["selection"]["precision_target"]
    out = {}
    for fold in cs.fold_names(split):
        t_cross = cs.cross_threshold(t_fold, fold)
        before = cs.at(cs.score_fold(split, fold), t_cross)
        after_rows = cs.score_fold(split, f"{fold}_st", data_fold=fold)
        after = cs.at(after_rows, t_cross) if after_rows else None
        keep = bool(after and after["precision"] == after["precision"] and after["precision"] >= target
                    and after["recall"] > before["recall"])
        out[fold] = {"t_cross": t_cross, "before": before, "after": after, "keep": keep}
        print(fold, "before P/R", round(before["precision"], 3) if before["precision"] == before["precision"] else None,
              round(before["recall"], 3), "after P/R",
              (round(after["precision"], 3) if after and after["precision"] == after["precision"] else None),
              (round(after["recall"], 3) if after else None), "keep" if keep else "drop")
    (REPO / "runs" / f"self_training{suffix}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "evaluate"])
    ap.add_argument("--split", choices=["chain", "video"], default="chain")
    a = ap.parse_args()
    {"build": build, "evaluate": evaluate}[a.step](a.split)
