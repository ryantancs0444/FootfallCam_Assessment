"""P3 step 11: synthetic tags pasted onto NEGATIVE-track crops of one fold's TRAINING period.

  - Paste one of tag_crop_0/1/2 onto the chest area of a negative crop: the upper-middle third of the person box
    (x in the middle third of the width, y in the upper 20-40% of the height).
  - Width = uniform(12, 24) x crop scale (the real tag is about 15-21 px in the frame), clipped to 20-80 crop px.
  - Random rotation 0-360 degrees, blended with the background.
  - Breakage (each applied with probability 0.3, several can combine): erasing 20-60% of the tag, dropping one bar,
    elastic warp, contrast reduction, blur.
  - Label box = bounding box of the pasted tag after rotation.
  - Synthetic crops are never also used as negatives.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import numpy as np

CHEST_X = (1 / 3, 2 / 3)
CHEST_Y = (0.2, 0.4)


def load_tag_crops(exemplar_dir: Path) -> dict[str, np.ndarray]:
    out = {}
    for name in ("tag_crop_0", "tag_crop_1", "tag_crop_2"):
        img = cv2.imread(str(exemplar_dir / f"{name}.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(exemplar_dir / f"{name}.png")
        out[name] = img
    return out


def breakage(tag: np.ndarray, rng: random.Random) -> tuple[np.ndarray, list[str]]:
    tag = tag.copy()
    applied: list[str] = []
    h, w = tag.shape[:2]
    if rng.random() < 0.3:  # erasing 20-60% of the area
        frac = rng.uniform(0.2, 0.6)
        eh, ew = max(1, int(h * math.sqrt(frac))), max(1, int(w * math.sqrt(frac)))
        y0, x0 = rng.randint(0, h - eh), rng.randint(0, w - ew)
        tag[y0:y0 + eh, x0:x0 + ew] = (tag.mean(axis=(0, 1))).astype(np.uint8)
        applied.append("erase")
    if rng.random() < 0.3:  # drop one bar: paint one dark vertical stripe in the card's middle band white
        xs = sorted({rng.randint(0, w - 1) for _ in range(3)})
        x = xs[len(xs) // 2]
        band = slice(h // 4, 3 * h // 4)
        tag[band, max(0, x - 1):min(w, x + 2)] = 255
        applied.append("drop_bar")
    if rng.random() < 0.3:  # elastic warp, small
        amp = 1.0
        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        dx = amp * np.sin(2 * np.pi * yy / max(4, h) + rng.uniform(0, 6.28)).astype(np.float32)
        dy = amp * np.sin(2 * np.pi * xx / max(4, w) + rng.uniform(0, 6.28)).astype(np.float32)
        tag = cv2.remap(tag, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        applied.append("warp")
    if rng.random() < 0.3:  # contrast reduction
        k = rng.uniform(0.4, 0.8)
        tag = np.clip((tag.astype(np.float32) - 128) * k + 128, 0, 255).astype(np.uint8)
        applied.append("contrast")
    if rng.random() < 0.3:  # blur
        tag = cv2.GaussianBlur(tag, (0, 0), rng.uniform(0.6, 1.5))
        applied.append("blur")
    return tag, applied


def rotate_full(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate with an expanded canvas. Returns (image, alpha mask)."""
    h, w = img.shape[:2]
    c = (w / 2.0, h / 2.0)
    m = cv2.getRotationMatrix2D(c, angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos) + 1, int(h * cos + w * sin) + 1
    m[0, 2] += nw / 2.0 - c[0]
    m[1, 2] += nh / 2.0 - c[1]
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), m, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
    return out, mask


def paste(crop: np.ndarray, person_crop: tuple[float, float, float, float], scale: float, tag_src: np.ndarray,
          rng: random.Random, width_frame_px: tuple[float, float] = (12, 24),
          width_clip: tuple[int, int] = (20, 80)) -> tuple[np.ndarray, tuple[int, int, int, int], dict]:
    """Paste one synthetic tag. person_crop is the person box in crop pixels (x1, y1, x2, y2).
    Returns (new crop, label box (x1, y1, x2, y2) in crop pixels, info)."""
    px1, py1, px2, py2 = person_crop
    pw, ph = px2 - px1, py2 - py1
    cx = rng.uniform(px1 + CHEST_X[0] * pw, px1 + CHEST_X[1] * pw)
    cy = rng.uniform(py1 + CHEST_Y[0] * ph, py1 + CHEST_Y[1] * ph)
    width = rng.uniform(*width_frame_px) * scale
    width = min(max(width, width_clip[0]), width_clip[1])
    th, tw = tag_src.shape[:2]
    height = width * th / tw
    tag = cv2.resize(tag_src, (max(2, round(width)), max(2, round(height))), interpolation=cv2.INTER_AREA)
    tag, applied = breakage(tag, rng)
    angle = rng.uniform(0, 360)
    rot, mask = rotate_full(tag, angle)
    rh, rw = rot.shape[:2]
    x0 = int(round(cx - rw / 2.0))
    y0 = int(round(cy - rh / 2.0))
    H, W = crop.shape[:2]
    out = crop.copy()
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(W, x0 + rw), min(H, y0 + rh)
    if xs1 <= xs0 or ys1 <= ys0:
        return out, (0, 0, 0, 0), {"applied": applied, "angle": angle, "skipped": True}
    sub_rot = rot[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
    sub_mask = mask[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] > 127
    region = out[ys0:ys1, xs0:xs1]
    region[sub_mask] = sub_rot[sub_mask]
    ys, xs = np.where(sub_mask)
    if len(xs) == 0:
        return out, (0, 0, 0, 0), {"applied": applied, "angle": angle, "skipped": True}
    label = (xs0 + int(xs.min()), ys0 + int(ys.min()), xs0 + int(xs.max()) + 1, ys0 + int(ys.max()) + 1)
    return out, label, {"applied": applied, "angle": round(angle, 1), "width_crop_px": round(width, 1)}
