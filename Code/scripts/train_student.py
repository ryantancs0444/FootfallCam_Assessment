"""Train the tag student (YOLO26n, 1 class) on one dataset. Playbook P4 step 1 settings.

Usage: .\\.venv\\Scripts\\python.exe scripts\\train_student.py --data data\\dataset\\chain\\foldA\\data.yaml --name chain_foldA
Output: runs/student/<name>/ (weights/best.pt, last.pt, results.csv)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default="0")
    ap.add_argument("--weights", default=str(REPO / "runs" / "weights" / "yolo26n.pt"))
    args = ap.parse_args()
    model = YOLO(args.weights)
    model.train(
        data=str(args.data), imgsz=320, epochs=args.epochs, patience=args.patience, batch=16,
        device=args.device, workers=2, seed=0, deterministic=True,
        project=str(REPO / "runs" / "student"), name=args.name, exist_ok=True, plots=False, verbose=False,
        degrees=180, flipud=0.5, fliplr=0.5, hsv_v=0.4, scale=0.5, erasing=0.4,
    )


if __name__ == "__main__":
    main()
