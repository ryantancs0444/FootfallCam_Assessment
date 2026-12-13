"""P6 step 2: the 10-minute human check. Shows one audit crop at 4x with its frame number.
The AI verdict is NOT shown. Keys:  y = visible   n = not visible   u = unsure   b = back   q = quit & save
Saves to outputs/eval/audit/audit_template.csv (human_verdict column) after every key; resumes where it stopped.
Usage: .\\.venv\\Scripts\\python.exe scripts\\human_check.py --video PATH
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "outputs" / "eval" / "audit" / "audit_template.csv"
KEYS = {ord("y"): "visible", ord("n"): "not_visible", ord("u"): "unsure"}


def load() -> list[dict]:
    with TEMPLATE.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(rows: list[dict]):
    with TEMPLATE.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def main():
    import sys
    sys.path.insert(0, str(REPO))
    from src.eval.audit import crop_cell
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    args = ap.parse_args()
    rows = load()
    persons = {}
    with (REPO / "outputs" / "sample_gpu" / "person_rows.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            persons[(int(r["frame"]), int(r["track_id"]))] = (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
    cap = cv2.VideoCapture(str(args.video))
    todo = [i for i, r in enumerate(rows) if not r["human_verdict"]]
    print(f"{len(todo)} left of {len(rows)}. Keys: y n u b q")
    pos = 0
    while 0 <= pos < len(todo):
        i = todo[pos]
        r = rows[i]
        frame_no, tid = int(r["frame"]), int(r["track_id"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            pos += 1
            continue
        cell = crop_cell(frame, persons[(frame_no, tid)], cell_h=480, cell_w=320)
        cv2.putText(cell, f"frame {frame_no}  ({pos + 1}/{len(todo)})", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("human check: y visible / n not / u unsure / b back / q quit", cell)
        k = cv2.waitKey(0) & 0xFF
        if k == ord("q"):
            break
        if k == ord("b"):
            pos = max(0, pos - 1)
            continue
        if k in KEYS:
            r["human_verdict"] = KEYS[k]
            save(rows)
            pos += 1
    cv2.destroyAllWindows()
    save(rows)
    done = sum(1 for r in rows if r["human_verdict"])
    print(f"saved: {done} of {len(rows)} human verdicts")


if __name__ == "__main__":
    main()
