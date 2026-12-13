"""P4 step 5: copy the final models into models/.

  models/tag_student.pt       final tag model
  models/person_yolo26s.pt    person detector (YOLO26s, run at 960)

Usage: .\\.venv\\Scripts\\python.exe scripts\\export_models.py [--tag-weights runs\\student\\chain_all\\weights\\last.pt]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag-weights", type=Path, default=REPO / "runs" / "student" / "chain_all" / "weights" / "last.pt")
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    shutil.copy2(args.tag_weights, MODELS / "tag_student.pt")
    shutil.copy2(REPO / "runs" / "weights" / "yolo26s.pt", MODELS / "person_yolo26s.pt")
    info = {"tag_student.pt": str(args.tag_weights.relative_to(REPO)),
            "person": "person_yolo26s.pt (YOLO26s, imgsz 960)"}
    (MODELS / "models.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
