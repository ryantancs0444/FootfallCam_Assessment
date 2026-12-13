"""Shared helpers for the P2 teacher spike.

Exemplars come from the PDF images (data/exemplars/, boxes from the spec in boxes.json).
Only the two templates that produced anchors (pdf_img_1, pdf_img_2) are needed for matching,
but all three exemplars are loaded so the teachers can try each one as a query.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EXEMPLAR_DIR = REPO / "data" / "exemplars"


def load_exemplars() -> dict[str, dict]:
    """Return {name: {"bgr": full image, "box": (x1, y1, x2, y2) tag box in that image}}."""
    meta = json.loads((EXEMPLAR_DIR / "boxes.json").read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for tag in meta["tags"]:
        name = Path(tag["file"]).stem
        bgr = cv2.imread(str(EXEMPLAR_DIR / tag["file"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(EXEMPLAR_DIR / tag["file"])
        out[name] = {"bgr": bgr, "box": tuple(int(v) for v in tag["xyxy"])}
    return out


def tag_crop(ex: dict) -> np.ndarray:
    x1, y1, x2, y2 = ex["box"]
    return ex["bgr"][y1:y2, x1:x2]


def keep_top(rows: list[dict], k: int = 10) -> list[dict]:
    """Keep the k highest-scoring rows (rows must share one crop and one variant)."""
    return sorted(rows, key=lambda r: r["score"], reverse=True)[:k]
