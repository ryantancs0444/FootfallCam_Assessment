"""P6 step 5: robustness. Makes transformed copies of the sample, runs the gpu profile on each, and
scores each run against the ORIGINAL run's frame-level staff_present (precision, recall, F1).

Transforms: rot90, rot180, mirror, bright_up (x1.3), bright_down (x0.7), blur (5x5 Gaussian),
down640 (resized to 640x480). Output: outputs/eval/robust/robustness.csv and .md.
Usage: .\\.venv\\Scripts\\python.exe scripts\\robustness.py --video PATH 
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.eval.metrics import frame_metrics  # noqa: E402

OUT = REPO / "outputs" / "eval" / "robust"


def transform(name: str, frame: np.ndarray) -> np.ndarray:
    if name == "rot90":
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if name == "rot180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    if name == "mirror":
        return cv2.flip(frame, 1)
    if name == "bright_up":
        return np.clip(frame.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    if name == "bright_down":
        return np.clip(frame.astype(np.float32) * 0.7, 0, 255).astype(np.uint8)
    if name == "blur":
        return cv2.GaussianBlur(frame, (5, 5), 0)
    if name == "down640":
        return cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
    raise ValueError(name)


TRANSFORMS = ["rot90", "rot180", "mirror", "bright_up", "bright_down", "blur", "down640"]


def make_video(src: Path, name: str) -> Path:
    dst = OUT / f"{name}.mp4"
    if dst.exists():
        return dst
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(transform(name, f))
    cap.release()
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        wr.write(f)
    wr.release()
    return dst


def staff_flags(run_dir: Path) -> dict[int, bool]:
    with (run_dir / "frame_summary.csv").open(encoding="utf-8") as f:
        return {int(r["frame"]): r["staff_present"] == "1" for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--profiles", nargs="+", default=["gpu"], choices=["gpu"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    py = str(REPO / ".venv" / "Scripts" / "python.exe")
    rows = []
    for prof in args.profiles:
        base = staff_flags(REPO / "outputs" / f"{args.video.stem}_{prof}")
        for t in TRANSFORMS:
            vid = make_video(args.video, t)
            run_dir = OUT / f"{t}_{prof}"
            if not (run_dir / "frame_summary.csv").exists():
                subprocess.run([py, str(REPO / "scripts" / "detect_staff.py"), "--video", str(vid),
                                "--profile", prof, "--out", str(OUT)], check=True)
            m = frame_metrics(staff_flags(OUT / f"{vid.stem}_{prof}"), base)
            rows.append({"profile": prof, "transform": t, "precision": round(m["precision"], 4),
                         "recall": round(m["recall"], 4), "f1": round(m["f1"], 4),
                         "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]})
            print(rows[-1], flush=True)
    with (OUT / "robustness.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    lines = ["| profile | transform | precision | recall | F1 | tp | fp | fn |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['profile']} | {r['transform']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
              f"{r['tp']} | {r['fp']} | {r['fn']} |" for r in rows]
    (OUT / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
