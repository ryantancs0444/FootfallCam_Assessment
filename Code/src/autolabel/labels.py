"""P3 step 6: one label per crop, from the two teachers, using the user's consensus function (K1).

Candidates per crop:
  - YOLOE rows with score >= operating_threshold (0.25), both prompts;
  - SAM 3 rows with score >= operating_threshold (0.50), both exemplars.
Before K1, boxes of the SAME teacher are merged per location (greedy NMS, IoU >= iou_thr), so that one teacher
never makes two votes at one tag (two boxes from one teacher can never make gold: K1 counts distinct teachers).

Then fuse_teacher_boxes (K1) gives gold and silver groups. Keep ONE label per crop, by tier first:
the highest-scoring gold if any gold exists, otherwise the highest-scoring silver. Never rank across tiers.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import yaml

from src.autolabel.consensus import TeacherBox, fuse_teacher_boxes, iou

REPO = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


def read_teacher_rows(path: Path) -> dict[str, list[dict]]:
    """crop_id -> rows (teacher, variant, score, box) from runs/teachers/<teacher>.csv."""
    out: dict[str, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["crop_id"]].append({
                "teacher": r["teacher"], "variant": r["variant"], "score": float(r["score"]),
                "box": (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])),
            })
    return out


def merge_same_teacher(rows: list[dict], iou_thr: float) -> list[dict]:
    """Greedy NMS over the rows of ONE teacher on ONE crop (all its prompts or exemplars together)."""
    kept: list[dict] = []
    for r in sorted(rows, key=lambda x: -x["score"]):
        if all(iou(r["box"], k["box"]) < iou_thr for k in kept):
            kept.append(r)
    return kept


def candidates_for_crop(rows: list[dict], cfg: dict) -> list[TeacherBox]:
    """Operating-threshold candidates for one crop, one box per teacher per location."""
    out: list[TeacherBox] = []
    for teacher in ("yoloe", "sam3"):
        thr = cfg["teachers"][teacher]["operating_threshold"]
        mine = [r for r in rows if r["teacher"] == teacher and r["score"] >= thr]
        for r in merge_same_teacher(mine, cfg["consensus"]["iou_thr"]):
            out.append(TeacherBox(teacher, r["box"], r["score"]))
    return out


def label_crop(cands: list[TeacherBox], cfg: dict):
    """The one label to keep for a crop: the best gold if any, else the best silver, else None."""
    weights = {t: cfg["teachers"][t]["weight"] for t in ("yoloe", "sam3")}
    labels = fuse_teacher_boxes(cands, weights, iou_thr=cfg["consensus"]["iou_thr"],
                                gold_votes=cfg["consensus"]["gold_votes"],
                                silver_score=cfg["consensus"]["silver_score"])
    golds = [l for l in labels if l.tier == "gold"]
    silvers = [l for l in labels if l.tier == "silver"]
    if golds:
        return max(golds, key=lambda l: l.score), labels
    if silvers:
        return max(silvers, key=lambda l: l.score), labels
    return None, labels


def run_labels(crop_ids: list[str], rows_by_crop: dict[str, list[dict]], cfg: dict = CFG) -> tuple[list[dict], dict]:
    """Label every crop. Returns (one row per labelled crop, statistics)."""
    out = []
    stats = {"crops": len(crop_ids), "gold": 0, "silver": 0, "none": 0,
             "both_gold_and_separate_silver": 0, "both_fire_iou_below_thr": 0}
    thr_y = cfg["teachers"]["yoloe"]["operating_threshold"]
    thr_s = cfg["teachers"]["sam3"]["operating_threshold"]
    for cid in crop_ids:
        rows = rows_by_crop.get(cid, [])
        cands = candidates_for_crop(rows, cfg)
        keep, all_labels = label_crop(cands, cfg)
        if any(l.tier == "gold" for l in all_labels) and any(l.tier == "silver" for l in all_labels):
            stats["both_gold_and_separate_silver"] += 1
        top_y = max((r for r in rows if r["teacher"] == "yoloe"), key=lambda r: r["score"], default=None)
        top_s = max((r for r in rows if r["teacher"] == "sam3"), key=lambda r: r["score"], default=None)
        if top_y and top_s and top_y["score"] >= thr_y and top_s["score"] >= thr_s \
                and iou(top_y["box"], top_s["box"]) < cfg["consensus"]["iou_thr"]:
            stats["both_fire_iou_below_thr"] += 1
        if keep is None:
            stats["none"] += 1
            continue
        stats[keep.tier] += 1
        out.append({"crop_id": cid, "tier": keep.tier, "x1": keep.box[0], "y1": keep.box[1],
                    "x2": keep.box[2], "y2": keep.box[3], "score": round(keep.score, 4),
                    "votes": keep.votes, "teachers": ";".join(keep.teachers)})
    return out, stats
