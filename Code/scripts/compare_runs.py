"""Frame-level agreement between two runs of detect_staff.py.

Usage:
  python scripts/compare_runs.py RUN_A RUN_B
RUN_A / RUN_B: an output folder (containing frame_summary.csv) or a frame_summary.csv file.
Example (two runs of the same video):
  python scripts/compare_runs.py outputs/sample_gpu outputs_rerun/sample_gpu
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path


def load(p: str) -> dict[int, tuple[int, int]]:
    path = Path(p)
    if path.is_dir():
        path = path / "frame_summary.csv"
    with path.open(encoding="utf-8") as f:
        return {int(r["frame"]): (int(r["staff_present"]), int(r["staff_count"])) for r in csv.DictReader(f)}


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = load(sys.argv[1]), load(sys.argv[2])
    frames = sorted(set(a) & set(b))
    if not frames:
        sys.exit("no frames in common")
    pres = sum(a[f][0] == b[f][0] for f in frames) / len(frames)
    cnt = sum(a[f][1] == b[f][1] for f in frames) / len(frames)
    print(f"frames compared: {len(frames)} (A {len(a)}, B {len(b)})")
    print(f"staff frames: A {sum(a[f][0] for f in frames)}, B {sum(b[f][0] for f in frames)}")
    print(f"agreement staff_present: {pres:.3f}")
    print(f"agreement staff_count:   {cnt:.3f}")


if __name__ == "__main__":
    main()
