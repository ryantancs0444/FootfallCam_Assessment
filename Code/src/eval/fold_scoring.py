"""Scoring of the fold students on their validation crops (shared by the P4/P5 selection scripts and evaluate.py).

score_fold: per-crop top score and localisation check (compare_splits, choose_thresholds, self_train).
score_val:  per-track (frame, score, is_pos) lists for K2 on validation (choose_hysteresis, evaluate).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.autolabel.consensus import iou

REPO = Path(__file__).resolve().parents[2]
FOLDS = ["foldA", "foldB"]
FOLD_MODELS = {"foldA": "chain_foldA_st", "foldB": "chain_foldB"}  # model name per fold (as in thresholds.json)


def fold_names(split: str) -> list[str]:
    """Folds of a dataset split: foldA, foldB for the two-fold splits; one per video for the video split."""
    p = REPO / "runs" / "dataset" / split / "split.json"
    if split == "video" and p.exists():
        return list(json.loads(p.read_text(encoding="utf-8"))["folds"])
    return list(FOLDS)


def fold_model(split: str, fold: str) -> str:
    """Model that scores a fold: the chain split keeps its self-trained fold A; others are '<split>_<fold>'."""
    return FOLD_MODELS[fold] if split == "chain" else f"{split}_{fold}"


def cross_threshold(t_by_fold: dict, fold: str) -> float:
    """The threshold applied to a fold: chosen on the OTHER folds (the largest, i.e. the strictest).
    With two folds this is simply the other fold's threshold."""
    return max(t for f, t in t_by_fold.items() if f != fold)


def read_label(p: Path, w: int, h: int):
    txt = p.read_text(encoding="utf-8").strip() if p.exists() else ""
    if not txt:
        return None
    _, cx, cy, bw, bh = map(float, txt.split()[:5])
    return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)


def score_fold(method: str, fold: str, data_fold: str | None = None) -> list[dict] | None:
    """data_fold: dataset fold to score on (default: same as fold; e.g. model foldA_st scores on foldA)."""
    wts = REPO / "runs" / "student" / f"{method}_{fold}" / "weights" / "best.pt"
    if not wts.exists():
        return None
    from ultralytics import YOLO

    model = YOLO(str(wts))
    root = REPO / "data" / "dataset" / method / (data_fold or fold)
    rows = []
    imgs = sorted((root / "images" / "val").glob("*.png"))
    for i in range(0, len(imgs), 64):
        batch = imgs[i:i + 64]
        res = model.predict([str(p) for p in batch], imgsz=320, conf=0.01, device=0, verbose=False)
        for p, r in zip(batch, res):
            img_h, img_w = r.orig_shape
            lab = read_label(root / "labels" / "val" / f"{p.stem}.txt", img_w, img_h)
            if len(r.boxes):
                k = int(r.boxes.conf.argmax())
                score = float(r.boxes.conf[k])
                box = tuple(float(v) for v in r.boxes.xyxy[k].tolist())
            else:
                score, box = 0.0, None
            rows.append({"name": p.stem, "pos": lab is not None, "score": score,
                         "loc_ok": bool(lab is not None and box is not None and iou(box, lab) >= 0.3)})
    return rows


def at(rows, t):
    tp = sum(1 for r in rows if r["pos"] and r["score"] >= t)
    fp = sum(1 for r in rows if not r["pos"] and r["score"] >= t)
    npos = sum(1 for r in rows if r["pos"])
    nneg = len(rows) - npos
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / npos if npos else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    return {"t": t, "tp": tp, "fp": fp, "precision": prec, "recall": rec, "f1": f1,
            "fp_rate": fp / nneg if nneg else float("nan"), "pred_pos": tp + fp}


def ap(rows):
    npos = sum(1 for r in rows if r["pos"])
    if npos == 0:
        return float("nan")
    s = sorted(rows, key=lambda r: -r["score"])
    tp = 0
    total = 0.0
    for i, r in enumerate(s, 1):
        if r["pos"] and r["score"] > 0:
            tp += 1
            total += tp / i
    return total / npos


def best_map50(method, fold):
    p = REPO / "runs" / "student" / f"{method}_{fold}" / "results.csv"
    if not p.exists():
        return float("nan"), None
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    key = next(k for k in rows[0] if k.strip() == "metrics/mAP50(B)")
    best = max(rows, key=lambda r: float(r[key]))
    return float(best[key]), int(float(best[next(k for k in rows[0] if k.strip() == "epoch")]))


def fmt(x):
    return "n/a" if x != x else f"{x:.3f}"


def score_val(model_name: str, data_fold: str, split: str = "chain") -> dict:
    """{track: [(frame, score, is_pos), ...]} ascending by frame, for the fold's val crops.
    Crop file names are '<pos|neg>_<track>_<frame>', or '<pos|neg>_<video>__<track>_<frame>' in the video split."""
    from ultralytics import YOLO

    model = YOLO(str(REPO / "runs" / "student" / model_name / "weights" / "best.pt"))
    root = REPO / "data" / "dataset" / split / data_fold
    imgs = sorted((root / "images" / "val").glob("*.png"))
    by_track: dict = {}
    for i in range(0, len(imgs), 64):
        batch = imgs[i:i + 64]
        res = model.predict([str(p) for p in batch], imgsz=320, conf=0.01, device=0, verbose=False)
        for p, r in zip(batch, res):
            kind, rest = p.stem.split("_", 1)
            track, frame = rest.rsplit("_", 1)
            track = track.split("__")[-1]  # drop the video prefix (one video per val fold)
            score = float(r.boxes.conf.max()) if len(r.boxes) else 0.0
            by_track.setdefault(int(track), []).append((int(frame), score, kind == "pos"))
    for lst in by_track.values():
        lst.sort()
    return by_track
