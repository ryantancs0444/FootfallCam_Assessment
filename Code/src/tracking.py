"""Person detection and tracking (P1 step 1).

YOLO26s, class 0 (person) only, ByteTrack, imgsz 960. Every tracked person in every
frame becomes one row of the CSV. The debug video draws the boxes and track IDs.

Frame numbers are 0-based indices in decoding order, matching cv2.VideoCapture.

Run from the project folder:
  python -m src.tracking --video "D:\\3. Learning AI\\Specifications\\sample.mp4" \
      --weights runs/weights/yolo26s.pt --out-csv data/tracks.csv \
      --out-video runs/tracking/tracks_debug.mp4 --summary runs/tracking
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.datapaths import add_video_name_arg, data_dir

PERSON_CLASS = 0
CSV_HEADER = ["frame", "track_id", "x1", "y1", "x2", "y2", "conf"]


def track_video(video: Path, weights: Path, out_csv: Path, out_video: Path | None,
                imgsz: int, conf: float, tracker: str, device: str) -> dict:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = None
    if out_video is not None:
        out_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    model = YOLO(str(weights))
    results = model.track(
        source=str(video),
        stream=True,
        persist=True,
        tracker=tracker,
        classes=[PERSON_CLASS],
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n_frames = 0
    n_rows = 0
    t0 = time.time()
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(CSV_HEADER)
        for frame_idx, r in enumerate(results):
            n_frames += 1
            boxes = r.boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                for tid, (x1, y1, x2, y2), c in zip(ids, xyxy, confs):
                    wr.writerow([frame_idx, tid, round(x1, 2), round(y1, 2),
                                 round(x2, 2), round(y2, 2), round(c, 4)])
                    n_rows += 1
            if writer is not None:
                writer.write(r.plot(line_width=1))
    if writer is not None:
        writer.release()
    runtime = time.time() - t0

    return {
        "frames_processed": n_frames,
        "rows": n_rows,
        "runtime_s": round(runtime, 2),
        "fps_processing": round(n_frames / runtime, 2) if runtime > 0 else None,
        "fps_source": fps,
    }


def summarise_tracks(csv_path: Path) -> dict:
    """Per-track length (frames seen, first and last frame)."""
    frames_by_track: dict[int, list[int]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames_by_track[int(row["track_id"])].append(int(row["frame"]))
    lengths = {tid: len(fr) for tid, fr in frames_by_track.items()}
    spans = {tid: (min(fr), max(fr)) for tid, fr in frames_by_track.items()}
    vals = sorted(lengths.values())
    dist = {}
    if vals:
        dist = {
            "min": vals[0],
            "median": vals[len(vals) // 2],
            "max": vals[-1],
            "p25": vals[len(vals) // 4],
            "p75": vals[(3 * len(vals)) // 4],
        }
    return {
        "track_count": len(lengths),
        "length_frames": dist,
        "tracks_under_10_frames": sum(1 for v in vals if v < 10),
        "per_track": {str(tid): {"frames": lengths[tid], "first": spans[tid][0], "last": spans[tid][1]}
                      for tid in sorted(lengths)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--weights", type=Path, default=Path("runs/weights/yolo26s.pt"))
    ap.add_argument("--out-csv", type=Path, default=None, help="default: data/tracks.csv (see --video-name)")
    ap.add_argument("--out-video", type=Path, default=None,
                    help="default: runs/tracking/tracks_debug.mp4 (see --video-name)")
    ap.add_argument("--no-video", action="store_true", help="skip the debug video")
    ap.add_argument("--summary", type=Path, default=None, help="default: runs/tracking (see --video-name)")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--device", default="0", help="0 = cuda:0 (gpu profile), cpu for CPU")
    add_video_name_arg(ap)
    args = ap.parse_args()
    run_dir = Path("runs/tracking") / args.video_name if args.video_name else Path("runs/tracking")
    args.out_csv = args.out_csv or data_dir(args.video_name) / "tracks.csv"
    args.out_video = args.out_video or run_dir / "tracks_debug.mp4"
    args.summary = args.summary or run_dir

    run = track_video(args.video, args.weights, args.out_csv,
                      None if args.no_video else args.out_video,
                      args.imgsz, args.conf, args.tracker, args.device)
    stats = summarise_tracks(args.out_csv)
    summary = {
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "tracker": args.tracker,
        "device": args.device,
        "classes": [PERSON_CLASS],
        "video": str(args.video),
        **run,
        **stats,
    }
    args.summary.mkdir(parents=True, exist_ok=True)
    (args.summary / "tracking_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_track"}, indent=2))


if __name__ == "__main__":
    main()
