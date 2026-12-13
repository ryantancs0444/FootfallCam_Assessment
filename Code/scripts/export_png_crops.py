"""P3 step 1: lossless PNG crops, re-cut from the video.

Same geometry as src/crops.py (padded box, crop, resize to the long side 320), but saved as PNG so
the teachers see exactly the pixels they saw in the spike.

Reads  data/crops/crops_index.csv  (track_id, frame, crop_path, crop_x0, crop_y0, crop_x1, crop_y1, scale, out_w, out_h)
Writes data/crops_png/<track>/<frame>.png  and  data/crops_png/crops_png_index.csv (same rows, png path)

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\export_png_crops.py --video "D:\\3. Learning AI\\Specifications\\sample.mp4"
  add --check to compare 20 random PNGs against their JPEGs (mean absolute difference, must be < 3)
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.datapaths import add_video_name_arg, data_dir  # noqa: E402

INDEX = REPO / "data" / "crops" / "crops_index.csv"
OUT = REPO / "data" / "crops_png"


def export(video: Path) -> int:
    rows = list(csv.DictReader(INDEX.open(newline="", encoding="utf-8")))
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[int(r["frame"])].append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    out_index = OUT / "crops_png_index.csv"
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    n_written = 0
    t0 = time.perf_counter()
    idx = -1
    with out_index.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(list(rows[0].keys()) + ["png_path"])
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            for r in by_frame.get(idx, []):
                x0, y0, x1, y1 = int(r["crop_x0"]), int(r["crop_y0"]), int(r["crop_x1"]), int(r["crop_y1"])
                crop = frame[y0:y1, x0:x1]
                scale = float(r["scale"])
                out_w, out_h = int(r["out_w"]), int(r["out_h"])
                interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
                img = cv2.resize(crop, (out_w, out_h), interpolation=interp)
                track_dir = OUT / r["track_id"]
                track_dir.mkdir(exist_ok=True)
                rel = f"{r['track_id']}/{idx}.png"
                cv2.imwrite(str(OUT / rel), img)
                wr.writerow(list(r.values()) + [rel])
                n_written += 1
    cap.release()
    print(f"wrote {n_written} PNG crops of {len(rows)} index rows in {time.perf_counter() - t0:.1f} s -> {OUT}")
    if n_written != len(rows):
        raise SystemExit(f"row mismatch: index has {len(rows)}, wrote {n_written}")
    return n_written


def check(n: int = 20, seed: int = 0) -> float:
    rows = list(csv.DictReader(INDEX.open(newline="", encoding="utf-8")))
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    diffs = []
    for r in sample:
        jpg = cv2.imread(str(INDEX.parent / r["crop_path"]), cv2.IMREAD_COLOR)
        png = cv2.imread(str(OUT / r["track_id"] / f"{r['frame']}.png"), cv2.IMREAD_COLOR)
        if jpg is None or png is None or jpg.shape != png.shape:
            raise SystemExit(f"shape or read problem for {r['track_id']}/{r['frame']}")
        diffs.append(float(np.mean(np.abs(jpg.astype(np.int16) - png.astype(np.int16)))))
    worst = max(diffs)
    print(f"JPEG vs PNG, {len(diffs)} random crops: mean abs diff min {min(diffs):.2f}, "
          f"max {worst:.2f} (limit 3)")
    if worst >= 3:
        raise SystemExit("JPEG/PNG difference too large; stop and report")
    return worst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    add_video_name_arg(ap)
    args = ap.parse_args()
    global INDEX, OUT
    INDEX = data_dir(args.video_name) / "crops" / "crops_index.csv"
    OUT = data_dir(args.video_name) / "crops_png"
    if args.check:
        check()
    else:
        export(args.video)
        check()


if __name__ == "__main__":
    sys.exit(main())
