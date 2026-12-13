"""P4 step 6: milliseconds per frame (person detection + tag model on every person crop).

  gpu: models/person_yolo26s.pt at 960 every frame + models/tag_student.pt at 320 on crops, cuda:0

Tracking, K2 and drawing are not included (P5). Video decoding is excluded from the timing.
Usage: .\\.venv\\Scripts\\python.exe scripts\\benchmark.py --video PATH [--frames 300] [--profiles gpu]
Writes runs/benchmark.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.crops import runtime_crop_box  # noqa: E402

MODELS = REPO / "models"


def crops_for(frame, boxes, long_side):
    h, w = frame.shape[:2]
    out = []
    for x1, y1, x2, y2 in boxes:
        a, b, c, d = runtime_crop_box((x1, y1, x2, y2), w, h)
        if c <= a or d <= b:
            continue
        crop = frame[b:d, a:c]
        s = long_side / max(c - a, d - b)
        out.append(cv2.resize(crop, (max(1, round((c - a) * s)), max(1, round((d - b) * s)))))
    return out


def read_frames(video: Path, n: int):
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def run(profile: str, frames: list[np.ndarray]) -> dict:
    from ultralytics import YOLO
    person = YOLO(str(MODELS / "person_yolo26s.pt"))
    tag = YOLO(str(MODELS / "tag_student.pt"))
    dev, p_sz, t_sz, every = 0, 960, 320, 1
    # warm-up
    for f in frames[:5]:
        person.predict(f, imgsz=p_sz, classes=[0], device=dev, verbose=False)
        tag.predict(crops_for(f, [(100, 100, 200, 300)], t_sz), imgsz=t_sz, device=dev, verbose=False)
    t_person = t_tag = 0.0
    n_crops = 0
    boxes = []
    t0 = time.perf_counter()
    for i, f in enumerate(frames):
        if i % every == 0:
            s = time.perf_counter()
            r = person.predict(f, imgsz=p_sz, classes=[0], conf=0.25, device=dev, verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy().tolist()
            t_person += time.perf_counter() - s
        cr = crops_for(f, boxes, t_sz)
        if cr:
            s = time.perf_counter()
            tag.predict(cr, imgsz=t_sz, conf=0.01, device=dev, verbose=False)
            t_tag += time.perf_counter() - s
            n_crops += len(cr)
    total = time.perf_counter() - t0
    n = len(frames)
    return {"frames": n, "ms_per_frame": round(1000 * total / n, 1), "fps": round(n / total, 1),
            "person_ms_per_frame": round(1000 * t_person / n, 1), "tag_ms_per_frame": round(1000 * t_tag / n, 1),
            "crops_per_frame": round(n_crops / n, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--profiles", nargs="+", default=["gpu"], choices=["gpu"])
    args = ap.parse_args()
    frames = read_frames(args.video, args.frames)
    out = {"machine": {"cpu": platform.processor(), "system": platform.platform()},
           "note": "tracking, K2 and drawing excluded; decode excluded"}
    for p in args.profiles:
        out[p] = run(p, frames)
        print(p, out[p])
    try:
        import torch
        out["machine"]["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    (REPO / "runs" / "benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
