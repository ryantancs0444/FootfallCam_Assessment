"""Person crops for every 2nd frame (P1 step 2).

Each tracked person box is padded by 15% of its size on every side and clipped to
the frame. The padded region is cut out and resized so its longer side is 320 px.
Crops go to <out>/<track_id>/<frame>.jpg.

crops_index.csv maps each crop back to the frame. For a point (u, v) in the crop:
  frame_x = crop_x0 + u / scale
  frame_y = crop_y0 + v / scale

Run from the project folder:
  python -m src.crops --video "D:\\3. Learning AI\\Specifications\\sample.mp4" \
      --tracks data/tracks.csv --out data/crops
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2

from src.datapaths import add_video_name_arg, data_dir

INDEX_HEADER = [
    "track_id", "frame", "crop_path",
    "person_x1", "person_y1", "person_x2", "person_y2",
    "crop_x0", "crop_y0", "crop_x1", "crop_y1",
    "scale", "out_w", "out_h",
]


RUNTIME_PAD = 0.15


def runtime_crop_box(box, frame_w: int, frame_h: int, pad: float = RUNTIME_PAD) -> tuple[int, int, int, int]:
    """Padded person box used at run time (detect_staff, benchmark, audit): floor rounding, clipped to the frame.
    It differs from padded_region (which rounds) by up to 1 px. Kept separate on purpose: the student's
    thresholds were chosen on run-time crops, so changing the rounding would change the scores."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    a, b = max(0, int(x1 - pad * bw)), max(0, int(y1 - pad * bh))
    c, d = min(frame_w, int(x2 + pad * bw)), min(frame_h, int(y2 + pad * bh))
    return a, b, c, d


def padded_region(box: tuple[float, float, float, float], pad: float,
                  frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Pad a box by pad * (its width, its height) on each side, then clip to the frame.
    Returns integer (x0, y0, x1, y1) with x1 and y1 exclusive."""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    px1 = max(0, int(round(x1 - pad * w)))
    py1 = max(0, int(round(y1 - pad * h)))
    px2 = min(frame_w, int(round(x2 + pad * w)))
    py2 = min(frame_h, int(round(y2 + pad * h)))
    return px1, py1, px2, py2


def make_crops(video: Path, tracks_csv: Path, out_dir: Path, every: int = 2,
               pad: float = 0.15, long_side: int = 320, jpeg_quality: int = 95) -> dict:
    # Group the person boxes by frame, keeping only the sampled frames.
    boxes_by_frame: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
    with tracks_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            if frame % every != 0:
                continue
            box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            boxes_by_frame[frame].append((int(row["track_id"]), box))

    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "crops_index.csv"
    per_track: dict[int, int] = defaultdict(int)
    n_crops = 0
    n_skipped_empty = 0

    cap = cv2.VideoCapture(str(video))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    with index_path.open("w", newline="", encoding="utf-8") as fidx:
        wr = csv.writer(fidx)
        wr.writerow(INDEX_HEADER)
        frame_idx = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            entries = boxes_by_frame.get(frame_idx)
            if not entries:
                continue
            for tid, box in entries:
                x0, y0, x1, y1 = padded_region(box, pad, frame_w, frame_h)
                if x1 <= x0 or y1 <= y0:
                    n_skipped_empty += 1
                    continue
                crop = frame[y0:y1, x0:x1]
                cw, ch = x1 - x0, y1 - y0
                scale = long_side / max(cw, ch)
                out_w = max(1, round(cw * scale))
                out_h = max(1, round(ch * scale))
                resized = cv2.resize(crop, (out_w, out_h),
                                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
                track_dir = out_dir / str(tid)
                track_dir.mkdir(exist_ok=True)
                rel = f"{tid}/{frame_idx}.jpg"
                cv2.imwrite(str(out_dir / rel), resized, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                wr.writerow([tid, frame_idx, rel,
                             *(round(v, 2) for v in box),
                             x0, y0, x1, y1, round(scale, 6), out_w, out_h])
                per_track[tid] += 1
                n_crops += 1
    cap.release()

    summary = {
        "video": str(video),
        "tracks_csv": str(tracks_csv),
        "every": every,
        "pad": pad,
        "long_side": long_side,
        "crops": n_crops,
        "tracks_with_crops": len(per_track),
        "skipped_empty_region": n_skipped_empty,
        "crops_per_track": {str(k): v for k, v in sorted(per_track.items())},
        "index": str(index_path),
    }
    (out_dir / "crops_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--tracks", type=Path, default=None, help="default: data/tracks.csv (see --video-name)")
    ap.add_argument("--out", type=Path, default=None, help="default: data/crops (see --video-name)")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--long-side", type=int, default=320)
    add_video_name_arg(ap)
    args = ap.parse_args()
    args.tracks = args.tracks or data_dir(args.video_name) / "tracks.csv"
    args.out = args.out or data_dir(args.video_name) / "crops"
    s = make_crops(args.video, args.tracks, args.out, args.every, args.pad, args.long_side)
    print(json.dumps({k: v for k, v in s.items() if k != "crops_per_track"}, indent=2))


if __name__ == "__main__":
    main()
