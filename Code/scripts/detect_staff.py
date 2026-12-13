"""P5: staff-tag detection on one video (gpu profile).

  gpu: models/person_yolo26s.pt at 960 on every frame, tag model models/tag_student.pt at 320, cuda:0

Per tracked person: tag score per frame (a tag shared by overlapping people goes to its owner) -> K2 (src/decision/hysteresis.py) -> visible frames.
Staff present in a frame = at least one track visible there. Several staff at once are allowed.

Usage (from the project folder):
  .\\.venv\\Scripts\\python.exe scripts\\detect_staff.py --video PATH --profile gpu
Writes outputs/<video_stem>_<profile>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.crops import runtime_crop_box  # noqa: E402
from src.decision.assemble import build_rows, build_segments, resolve_shared_tags, visibility  # noqa: E402

MODELS = REPO / "models"
TRACKER = "bytetrack.yaml"
PROFILES = {
    "gpu": {"person": MODELS / "person_yolo26s.pt", "tag": MODELS / "tag_student.pt",
            "p_size": 960, "t_size": 320, "every": 1, "device": 0},
}


def detect_people(video: Path, person, every: int, p_size: int, device) -> tuple[dict, int, float]:
    """Pass 1: person boxes with track IDs on every `every`-th frame."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    det, f = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f % every == 0:
            r = person.track(frame, persist=True, tracker=TRACKER, classes=[0], imgsz=p_size,
                             conf=0.25, device=device, verbose=False)[0]
            d = {}
            if r.boxes is not None and r.boxes.id is not None:
                for tid, xyxy in zip(r.boxes.id.int().cpu().tolist(), r.boxes.xyxy.cpu().numpy().tolist()):
                    d[int(tid)] = tuple(xyxy)
            det[f] = d
        f += 1
    cap.release()
    return det, f, fps


def fill_boxes(det: dict, n_frames: int, every: int) -> dict:
    """Boxes for every frame. Between two detected frames, a track present in both gets a
    linear interpolation; after the last detection, the last boxes are held."""
    out = {}
    for f in range(n_frames):
        if f in det:
            out[f] = det[f]
            continue
        lo = f - (f % every)
        hi = lo + every
        a = det.get(lo, {})
        if hi in det:
            b = det[hi]
            t = (f - lo) / every
            out[f] = {tid: tuple(a[tid][k] + t * (b[tid][k] - a[tid][k]) for k in range(4))
                      for tid in a if tid in b}
        else:
            out[f] = dict(a)
    return out


def score_tags(video: Path, boxes_by_frame: dict, tag, t_size: int, device) -> dict:
    """Pass 2: for every person box, the tag model's best confidence in the padded crop.
    Returns {frame: {track_id: (box, score, tag_box_in_frame_or_None)}}. A tag found by several
    overlapping people counts only for its owner (resolve_shared_tags)."""
    cap = cv2.VideoCapture(str(video))
    out, f = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes = boxes_by_frame.get(f, {})
        h, w = frame.shape[:2]
        meta, crops = [], []
        for tid, box in boxes.items():
            a, b, c, d = runtime_crop_box(box, w, h)
            if c <= a or d <= b:
                continue
            crop = frame[b:d, a:c]
            s = t_size / max(c - a, d - b)
            crops.append(cv2.resize(crop, (max(1, round((c - a) * s)), max(1, round((d - b) * s)))))
            meta.append((tid, box, a, b, s))
        res = tag.predict(crops, imgsz=t_size, conf=0.01, device=device, verbose=False) if crops else []
        row = {}
        for (tid, box, a, b, s), r in zip(meta, res):
            score, tbox = 0.0, None
            if r.boxes is not None and len(r.boxes):
                confs = r.boxes.conf.cpu().numpy()
                i = int(np.argmax(confs))
                score = float(confs[i])
                u1, v1, u2, v2 = r.boxes.xyxy.cpu().numpy()[i]
                tbox = (a + u1 / s, b + v1 / s, a + u2 / s, b + v2 / s)
            row[tid] = (tuple(box), score, tbox)
        out[f] = resolve_shared_tags(row)
        f += 1
    cap.release()
    return out


def draw_video(video: Path, out_path: Path, results: dict, visible: dict, fps: float):
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        row = results.get(f, {})
        n_staff = 0
        for tid, (box, score, tbox) in row.items():
            is_staff = visible.get(tid, {}).get(f, False)
            n_staff += int(is_staff)
            x1, y1, x2, y2 = (int(v) for v in box)
            colour = (0, 255, 0) if is_staff else (128, 128, 128)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(frame, f"ID {tid} {score:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
            if is_staff and tbox is not None:
                t1, u1, t2, u2 = (int(v) for v in tbox)
                cv2.rectangle(frame, (t1, u1), (t2, u2), (0, 255, 255), 2)
        cv2.rectangle(frame, (0, 0), (260, 28), (0, 0, 0), -1)
        cv2.putText(frame, f"Staff present: {n_staff}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if n_staff else (200, 200, 200), 2)
        cv2.putText(frame, f"frame {f}", (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        wr.write(frame)
        f += 1
    cap.release()
    wr.release()


def save_trajectories(video: Path, out_path: Path, staff_rows: list[dict]):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    samples = []
    for idx in np.linspace(0, max(0, n - 1), 31).astype(int)[:30]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            samples.append(fr)
    cap.release()
    bg = np.median(np.stack(samples), axis=0).astype(np.uint8) if samples else np.zeros((720, 960, 3), np.uint8)
    paths: dict = {}
    for r in staff_rows:
        if r["staff_present"]:
            paths.setdefault(r["track_id"], []).append((int(float(r["x"])), int(float(r["y"]))))
    palette = [(0, 255, 0), (255, 0, 255), (0, 200, 255), (255, 128, 0), (128, 0, 255), (0, 255, 255)]
    for i, (tid, pts) in enumerate(sorted(paths.items())):
        colour = palette[i % len(palette)]
        for p, q in zip(pts, pts[1:]):
            cv2.line(bg, p, q, colour, 2)
        cv2.circle(bg, pts[0], 6, colour, -1)
    cv2.imwrite(str(out_path), bg)


def save_timeline(out_path: Path, frame_rows: list[dict], fps: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [r["time_s"] for r in frame_rows]
    c = [r["staff_count"] for r in frame_rows]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.step(t, c, where="post", color="tab:green")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("staff count")
    ax.set_yticks(range(0, max(c + [1]) + 1))
    ax.set_title("Staff visible per frame")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict], header: list[str]):
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=header)
        wr.writeheader()
        wr.writerows(rows)


def peak_ram_mb() -> float | None:
    """Peak working set of this process in MB (Windows), else current RSS; None without psutil."""
    try:
        import psutil
    except ImportError:
        return None
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--profile", choices=["gpu"], default="gpu")
    ap.add_argument("--out", type=Path, default=REPO / "outputs")
    ap.add_argument("--device", default=None, help="override the CUDA device (default 0)")
    ap.add_argument("--t-low", type=float, default=None, help="override config decision.t_low")
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    dec = cfg["decision"]
    t_high, link_window, max_gap = dec["t_high"], dec["link_window"], dec["max_gap"]
    t_low = args.t_low if args.t_low is not None else dec["t_low"]
    if t_low is None:
        sys.exit("decision.t_low is null in config.yaml: run scripts/choose_hysteresis.py first or pass --t-low")

    prof = dict(PROFILES[args.profile])
    device = args.device if args.device is not None else prof["device"]

    from ultralytics import YOLO
    person = YOLO(str(prof["person"]))
    tag = YOLO(str(prof["tag"]))

    out_dir = args.out / f"{args.video.stem}_{args.profile}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    det, n_frames, fps = detect_people(args.video, person, prof["every"], prof["p_size"], device)
    boxes = fill_boxes(det, n_frames, prof["every"])
    results = score_tags(args.video, boxes, tag, prof["t_size"], device)
    processing_s = time.perf_counter() - t0

    track_obs: dict = {}
    for f in range(n_frames):
        for tid, (box, score, _) in results.get(f, {}).items():
            track_obs.setdefault(tid, []).append((f, box, score))
    visible = visibility(track_obs, t_high, t_low, link_window, max_gap)

    frame_rows, staff_rows = build_rows(n_frames, fps, track_obs, visible)
    seg_rows = build_segments(frame_rows, visible, fps)
    write_csv(out_dir / "frames.csv", staff_rows,
              ["frame", "time_s", "staff_present", "staff_count", "track_id", "x", "y",
               "x1", "y1", "x2", "y2", "tag_score"])
    write_csv(out_dir / "frame_summary.csv", frame_rows,
              ["frame", "time_s", "staff_present", "staff_count", "track_ids", "xs", "ys"])
    write_csv(out_dir / "segments.csv", seg_rows,
              ["scope", "track_id", "start_frame", "end_frame", "start_s", "end_s", "n_frames"])

    # Every person box on every frame (for the audit sample and the evaluation).
    person_rows = []
    for f in range(n_frames):
        for tid, (box, score, tbox) in sorted(results.get(f, {}).items()):
            person_rows.append({"frame": f, "track_id": tid, "x1": round(box[0], 1), "y1": round(box[1], 1),
                                "x2": round(box[2], 1), "y2": round(box[3], 1), "tag_score": round(score, 4),
                                "visible": int(visible.get(tid, {}).get(f, False))})
    write_csv(out_dir / "person_rows.csv", person_rows,
              ["frame", "track_id", "x1", "y1", "x2", "y2", "tag_score", "visible"])

    draw_video(args.video, out_dir / "annotated.mp4", results, visible, fps)
    save_timeline(out_dir / "timeline.png", frame_rows, fps)
    save_trajectories(args.video, out_dir / "trajectory.png", staff_rows)

    counts = [r["staff_count"] for r in frame_rows]
    summary = {
        "video": str(args.video), "profile": args.profile, "device": str(device),
        "frames": n_frames, "fps": fps,
        "processing_s": round(processing_s, 2),
        "ms_per_frame": round(1000 * processing_s / max(1, n_frames), 2),
        "person_model": str(prof["person"].relative_to(REPO)), "tag_model": str(prof["tag"].relative_to(REPO)),
        "person_imgsz": prof["p_size"], "tag_imgsz": prof["t_size"], "person_every": prof["every"],
        "tracker": TRACKER,
        "config": {"t_high": t_high, "t_low": t_low, "link_window": link_window, "max_gap": max_gap},
        "tracks": len(track_obs), "staff_tracks": sum(1 for t in visible if any(visible[t].values())),
        "frames_with_staff": sum(1 for c in counts if c >= 1),
        "staff_count_max": max(counts) if counts else 0,
        "frames_with_2plus_staff": sum(1 for c in counts if c >= 2),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "peak_ram_mb": peak_ram_mb(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("profile", "frames", "processing_s", "ms_per_frame",
                                              "staff_count_max", "frames_with_2plus_staff", "peak_ram_mb")}, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
