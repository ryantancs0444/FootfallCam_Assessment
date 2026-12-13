"""P6 step 2: audit sample. Draws ~150 person crops from the gpu run, in strata, and writes
numbered grids (5x6 cells) plus audit_template.csv. Verdicts are filled in later:
the AI verdict by viewing the grids, the human verdict by scripts/human_check.py.

Strata (from the gpu run's person_rows.csv):
  predicted positive  60   visible == 1
  borderline          30   not used above; tag score in [t_low, t_high] or within +-0.1 of t_high
  predicted negative  45   the rest (visible == 0)
  multi-staff         15   frames with staff_count >= 2, taken from predicted positives (filled to 15 if possible)
Seeded (seed 0). Labelled "AI-audited" everywhere: never ground truth.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np

from src.crops import runtime_crop_box

CELL_H = 240
CELL_W = 160
GRID_COLS, GRID_ROWS = 6, 5


def load_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sample(rows: list[dict], frame_rows: list[dict], t_low: float, t_high: float, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    multi = {int(r["frame"]) for r in frame_rows if int(r["staff_count"]) >= 2}
    rows = [dict(r, frame=int(r["frame"]), track_id=int(r["track_id"]), tag_score=float(r["tag_score"]),
                 visible=int(r["visible"])) for r in rows]
    pos = [r for r in rows if r["visible"] == 1]
    border = [r for r in rows if r["visible"] == 0 and (t_low <= r["tag_score"] <= t_high
                                                      or abs(r["tag_score"] - t_high) <= 0.1)]
    neg = [r for r in rows if r["visible"] == 0]
    multi_pos = [r for r in pos if r["frame"] in multi]

    chosen, used = [], set()

    def take(pool, n, stratum):
        cand = [r for r in pool if (r["frame"], r["track_id"]) not in used]
        rng.shuffle(cand)
        for r in cand[:n]:
            used.add((r["frame"], r["track_id"]))
            chosen.append(dict(r, stratum=stratum))

    take(multi_pos, 15, "multi_staff")
    # predicted positive: 60 in total, multi-staff crops counted inside it
    n_multi = sum(1 for c in chosen if c["stratum"] == "multi_staff")
    take(pos, 60 - n_multi, "predicted_positive")
    take(border, 30, "borderline")
    take(neg, 45, "predicted_negative")
    return chosen


def crop_cell(frame: np.ndarray, box, cell_h: int = CELL_H, cell_w: int = CELL_W) -> np.ndarray:
    h, w = frame.shape[:2]
    a, b, c, d = runtime_crop_box(box, w, h)
    crop = frame[b:d, a:c]
    s = min(cell_h / max(1, crop.shape[0]), cell_w / max(1, crop.shape[1]))
    img = cv2.resize(crop, (max(1, round(crop.shape[1] * s)), max(1, round(crop.shape[0] * s))))
    cell = np.zeros((cell_h, cell_w, 3), np.uint8)
    y0, x0 = (cell_h - img.shape[0]) // 2, (cell_w - img.shape[1]) // 2
    cell[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return cell


def write_grids(video: Path, chosen: list[dict], out_dir: Path) -> list[dict]:
    """Writes grid_XX.jpg (30 numbered cells each) and returns the template rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_frame: dict[int, list[int]] = {}
    for i, r in enumerate(chosen):
        by_frame.setdefault(r["frame"], []).append(i)
    cells: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video))
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for i in by_frame.get(f, []):
            r = chosen[i]
            box = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
            cells[i] = crop_cell(frame, box)
        f += 1
    cap.release()

    per_grid = GRID_COLS * GRID_ROWS
    template = []
    for i, r in enumerate(chosen):
        audit_id = i + 1
        grid_no = i // per_grid + 1
        cell_no = i % per_grid
        template.append({"audit_id": audit_id, "grid": f"grid_{grid_no:02d}.jpg", "cell": cell_no + 1,
                         "frame": r["frame"], "track_id": r["track_id"], "stratum": r["stratum"],
                         "tag_score": r["tag_score"], "visible_pred": r["visible"],
                         "ai_verdict": "", "human_verdict": ""})
    for g in range(1, (len(chosen) - 1) // per_grid + 2):
        canvas = np.full((CELL_H * GRID_ROWS, CELL_W * GRID_COLS, 3), 40, np.uint8)
        for k in range(per_grid):
            i = (g - 1) * per_grid + k
            if i >= len(chosen):
                break
            r0, c0 = divmod(k, GRID_COLS)
            y, x = r0 * CELL_H, c0 * CELL_W
            canvas[y:y + CELL_H, x:x + CELL_W] = cells.get(i, np.zeros((CELL_H, CELL_W, 3), np.uint8))
            cv2.putText(canvas, f"#{k + 1}", (x + 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imwrite(str(out_dir / f"grid_{g:02d}.jpg"), canvas)
    return template


def write_template(template: list[dict], path: Path):
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(template[0].keys()))
        wr.writeheader()
        wr.writerows(template)


def main():
    import argparse
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="outputs/<video>_gpu folder")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/eval/audit"))
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    dec = yaml.safe_load((repo / "config.yaml").read_text(encoding="utf-8"))["decision"]
    rows = load_csv(args.run / "person_rows.csv")
    frame_rows = load_csv(args.run / "frame_summary.csv")
    chosen = sample(rows, frame_rows, dec["t_low"], dec["t_high"])
    template = write_grids(args.video, chosen, args.out)
    write_template(template, args.out / "audit_template.csv")
    print(f"{len(chosen)} crops; grids in {args.out}")


if __name__ == "__main__":
    main()
