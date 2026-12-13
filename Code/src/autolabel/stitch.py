"""P3 step 7: track stitching with a position check.

Stitch track A to track B only if:
  - B's first frame is after A's last frame, and gap = B.first - A.last - 1 <= max_gap_frames;
  - A's centre, predicted at B's first frame with A's velocity, is within the tolerance of B's first centre;
  - the match is unique: A has exactly one qualifying successor AND B has exactly one qualifying predecessor.

Tolerance:  fixed     -> frac x diagonal
            per_frame -> frac x diagonal x (gap + 1)      (the user's choice, 10 Dec)
The diagonal is computed from the video size, never hard-coded.
Velocity: from A's last `velocity_frames` ROWS (not frame numbers: tracks have holes), using the
earliest and latest of those rows: (centre_last - centre_earliest) / (frame_last - frame_earliest).
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

Point = tuple[int, float, float]  # (frame, cx, cy) in frame pixels


def load_centres(tracks_csv: Path) -> dict[int, list[Point]]:
    """Person-box centres per track from data/tracks.csv, sorted by frame."""
    out: dict[int, list[Point]] = defaultdict(list)
    with tracks_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            out[int(r["track_id"])].append((int(r["frame"]), (x1 + x2) / 2.0, (y1 + y2) / 2.0))
    for tid in out:
        out[tid].sort()
    return dict(out)


def velocity(rows: list[Point], velocity_frames: int = 5) -> tuple[float, float]:
    """Velocity in px per frame from the last `velocity_frames` rows of a track."""
    if len(rows) < 2:
        return (0.0, 0.0)
    last = rows[-velocity_frames:]
    f0, x0, y0 = last[0]
    f1, x1, y1 = last[-1]
    if f1 == f0:
        return (0.0, 0.0)
    return ((x1 - x0) / (f1 - f0), (y1 - y0) / (f1 - f0))


def tolerance_px(width: int, height: int, frac: float, gap: int, mode: str) -> float:
    diag = math.sqrt(width * width + height * height)
    base = frac * diag
    if mode == "fixed":
        return base
    if mode == "per_frame":
        return base * (gap + 1)
    raise ValueError(f"unknown tolerance mode {mode!r}")


def qualifying_pairs(tracks: dict[int, list[Point]], width: int, height: int, *, max_gap: int = 10,
                     velocity_frames: int = 5, frac: float = 0.01, mode: str = "per_frame") -> list[dict]:
    """Every (A, B) pair that passes the time and position tests (before the uniqueness test)."""
    ends = {tid: rows[-1] for tid, rows in tracks.items() if rows}
    starts = {tid: rows[0] for tid, rows in tracks.items() if rows}
    pairs = []
    for a, rows_a in tracks.items():
        if not rows_a:
            continue
        fa, xa, ya = ends[a]
        vx, vy = velocity(rows_a, velocity_frames)
        for b, rows_b in tracks.items():
            if b == a or not rows_b:
                continue
            fb, xb, yb = starts[b]
            if fb <= fa:
                continue
            gap = fb - fa - 1
            if gap > max_gap:
                continue
            dt = fb - fa
            px, py = xa + vx * dt, ya + vy * dt
            dist = math.hypot(xb - px, yb - py)
            tol = tolerance_px(width, height, frac, gap, mode)
            if dist <= tol:
                pairs.append({"a": a, "b": b, "gap": gap, "pred_dist_px": round(dist, 2),
                              "tol_px": round(tol, 2), "mode": mode})
    return pairs


def find_stitches(tracks: dict[int, list[Point]], width: int, height: int, *, max_gap: int = 10,
                  velocity_frames: int = 5, frac: float = 0.01, mode: str = "per_frame",
                  require_unique: bool = True) -> list[dict]:
    """Stitches that pass the rule. With require_unique, ambiguous matches are refused on both sides."""
    pairs = qualifying_pairs(tracks, width, height, max_gap=max_gap, velocity_frames=velocity_frames,
                             frac=frac, mode=mode)
    if not require_unique:
        return pairs
    succ = defaultdict(list)
    pred = defaultdict(list)
    for p in pairs:
        succ[p["a"]].append(p)
        pred[p["b"]].append(p)
    return [p for p in pairs if len(succ[p["a"]]) == 1 and len(pred[p["b"]]) == 1]


def diagnostic(tracks: dict[int, list[Point]], width: int, height: int, settings: list[tuple[str, float]],
               max_gap: int = 10, velocity_frames: int = 5) -> list[dict]:
    """Number of unambiguous stitches for each (mode, fraction). Diagnostic only."""
    rows = []
    for mode, frac in settings:
        st = find_stitches(tracks, width, height, max_gap=max_gap, velocity_frames=velocity_frames,
                           frac=frac, mode=mode, require_unique=True)
        rows.append({"mode": mode, "frac": frac, "stitches": len(st),
                     "tol_at_gap0_px": round(tolerance_px(width, height, frac, 0, mode), 2)})
    return rows


def write_stitches(stitches: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["a", "b", "gap", "pred_dist_px", "tol_px", "mode"])
        wr.writeheader()
        for s in stitches:
            wr.writerow(s)
