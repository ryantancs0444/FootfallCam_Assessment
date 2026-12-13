"""Print video metadata, count decoded frames, and save a contact sheet.

Metadata comes from OpenCV. The decoded count is found by reading every frame, so it
catches containers whose frame-count header is wrong. The contact sheet is a 4x4 grid
of evenly spaced frames, each labelled with its frame number.

Output: runs/video_info/contact_sheet.jpg (gitignored)

Usage (from the project folder):
  python scripts/video_info.py --video "D:\\3. Learning AI\\Specifications\\sample.mp4"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRID_COLS = 4
GRID_ROWS = 4
THUMB_W = 240
THUMB_H = 180


def fourcc_to_str(value: float) -> str:
    code = int(value)
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip()


def read_metadata(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {path}")
    info = {
        "frames_header": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS), 3),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "codec": fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    cap.release()
    return info


def count_decoded(path: Path) -> int:
    """Count frames by decoding them all (the header count can be wrong)."""
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def grab_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode sequentially and keep only the wanted frame indices."""
    cap = cv2.VideoCapture(str(path))
    kept: dict[int, np.ndarray] = {}
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n in wanted:
            kept[n] = frame
        n += 1
    cap.release()
    return kept


def contact_sheet(frames: dict[int, np.ndarray], indices: list[int]) -> np.ndarray:
    sheet = np.zeros((GRID_ROWS * THUMB_H, GRID_COLS * THUMB_W, 3), dtype=np.uint8)
    for k, idx in enumerate(indices):
        r, c = divmod(k, GRID_COLS)
        thumb = cv2.resize(frames[idx], (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, f"frame {idx}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2, cv2.LINE_AA)
        sheet[r * THUMB_H:(r + 1) * THUMB_H, c * THUMB_W:(c + 1) * THUMB_W] = thumb
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "video_info")
    args = ap.parse_args()

    meta = read_metadata(args.video)
    decoded = count_decoded(args.video)
    n_slots = GRID_COLS * GRID_ROWS
    indices = np.linspace(0, decoded - 1, n_slots).round().astype(int).tolist()
    kept = grab_frames(args.video, set(indices))
    missing = [i for i in indices if i not in kept]
    if missing:
        raise SystemExit(f"could not read frames {missing}")

    meta["frames_decoded"] = decoded
    meta["duration_s"] = round(decoded / meta["fps"], 3) if meta["fps"] else None
    meta["contact_sheet_frames"] = indices

    args.out.mkdir(parents=True, exist_ok=True)
    sheet_path = args.out / "contact_sheet.jpg"
    cv2.imwrite(str(sheet_path), contact_sheet(kept, indices), [cv2.IMWRITE_JPEG_QUALITY, 92])
    meta["contact_sheet"] = str(sheet_path)

    print(json.dumps(meta, indent=2))
    (args.out / "video_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
