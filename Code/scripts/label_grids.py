"""P3 step 13 grids: label tiers, synthetic tags and the chain audit. Output: runs/labels/grids/*.jpg

Usage: .\\.venv\\Scripts\\python.exe scripts\\label_grids.py   (add --video-name NAME for another video:
       tier and chain grids only, written to runs/labels/NAME/grids/)
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.datapaths import add_video_name_arg, data_dir, labels_runs_dir  # noqa: E402

PNG = REPO / "data" / "crops_png"
OUT = REPO / "runs" / "labels" / "grids"
CELL = 200
COLOURS = {"gold": (0, 215, 255), "silver": (192, 192, 192), "propagated": (0, 200, 0),
           "gold_conflict": (0, 0, 255), "silver_rejected": (255, 0, 255)}


def cell(img, title, box=None, colour=(0, 255, 255)):
    if box is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
    h, w = img.shape[:2]
    s = CELL / max(h, w)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
    canvas = np.full((CELL + 18, CELL, 3), 30, np.uint8)
    canvas[18:18 + img.shape[0], :img.shape[1]] = img
    cv2.putText(canvas, title[:30], (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return canvas


def grid(cells, cols, path):
    if not cells:
        return
    rows = [cells[i:i + cols] for i in range(0, len(cells), cols)]
    blank = np.full_like(cells[0], 30)
    img = np.vstack([np.hstack(r + [blank] * (cols - len(r))) for r in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(path.relative_to(REPO), len(cells))


def main():
    ap = argparse.ArgumentParser()
    add_video_name_arg(ap)
    args = ap.parse_args()
    global PNG, OUT
    PNG = data_dir(args.video_name) / "crops_png"
    OUT = labels_runs_dir(args.video_name) / "grids"
    lab_dir = data_dir(args.video_name) / "labels"
    rng = random.Random(0)
    labels = list(csv.DictReader((lab_dir / "labels.csv").open(encoding="utf-8")))
    by = defaultdict(list)
    for r in labels:
        by[r["tier"]].append(r)
    for tier in ("gold", "silver", "propagated", "gold_conflict", "silver_rejected"):
        rows = sorted(by.get(tier, []), key=lambda r: (int(r["frame"]), int(r["track_id"])))
        if len(rows) > 40:
            rows = sorted(rng.sample(rows, 40), key=lambda r: int(r["frame"]))
        cells = []
        for r in rows:
            img = cv2.imread(str(PNG / r["track_id"] / f"{r['frame']}.png"))
            box = tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")) if r["x1"] else None
            cells.append(cell(img, f"{tier[:6]} t{r['track_id']} f{r['frame']} {r['score']}", box, COLOURS[tier]))
        grid(cells, 8, OUT / f"tier_{tier}.jpg")

    syn = [] if args.video_name else \
        sorted((REPO / "data" / "dataset" / "chain" / "foldA" / "images" / "train").glob("syn_*.png"))
    cells = []
    for p in syn[:24]:
        img = cv2.imread(str(p))
        lab = (p.parent.parent.parent / "labels" / "train" / f"{p.stem}.txt").read_text().split()
        h, w = img.shape[:2]
        cx, cy, bw, bh = (float(v) for v in lab[1:5])
        box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        cells.append(cell(img, p.stem, box, (255, 255, 0)))
    grid(cells, 8, OUT / "synthetic_chain_foldA.jpg")

    classes = list(csv.DictReader((lab_dir / "track_classes.csv").open(encoding="utf-8")))
    staff = sorted((r for r in classes if r["class"] == "staff"), key=lambda r: (int(r["chain_id"]), int(r["first_frame"])))
    lab_by_track = defaultdict(list)
    for r in labels:
        if r["tier"] in ("gold", "silver", "propagated"):
            lab_by_track[r["track_id"]].append(r)
    cells = []
    for r in staff:
        t = r["track_id"]
        frames = sorted(int(p.stem) for p in (PNG / t).glob("*.png"))
        if not frames:
            continue
        picks = sorted({frames[0], frames[len(frames) // 2], frames[-1]})
        for f in picks:
            img = cv2.imread(str(PNG / t / f"{f}.png"))
            cells.append(cell(img, f"c{r['chain_id']} t{t} f{f} g{r['n_gold']}"))
    grid(cells, 9, OUT / "staff_chains_first_mid_last.jpg")


if __name__ == "__main__":
    main()
