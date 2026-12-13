"""P3 step 9: temporal check and propagation, per staff chain, in frame numbers.

Relative tag centre (frame px): u = (tag_cx - person_x1) / person_w, v = (tag_cy - person_y1) / person_h.
Distance between two relative centres is Euclidean in (u, v) units (a choice; recorded in DECISIONS.md).

  gold       : kept, unless another gold on the same chain within +-3 frames is more than max_rel_shift away
               -> both become gold_conflict.
  silver     : training positive only if a KEPT gold on the same chain is within +-3 frames and within max_rel_shift.
               Otherwise silver_rejected.
  propagated : between two kept golds f1 < f2 (f2 - f1 <= 12), a crop with no kept label gets a label if a
               teacher detection at score >= low_threshold has a relative centre within max_rel_shift of the
               linear interpolation of the two golds' relative centres.
  staff_unlabelled : a staff-chain crop with no accepted label (excluded from positives and negatives).
"""
from __future__ import annotations

import math


def rel_centre(box, person) -> tuple[float, float]:
    """box and person are (x1, y1, x2, y2) in frame px."""
    bx = (box[0] + box[2]) / 2.0
    by = (box[1] + box[3]) / 2.0
    pw = max(1e-6, person[2] - person[0])
    ph = max(1e-6, person[3] - person[1])
    return ((bx - person[0]) / pw, (by - person[1]) / ph)


def rel_dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def mark_gold(golds: list[dict], window: int, max_shift: float) -> None:
    """golds: dicts with frame, rel (u, v), and key 'tier' set to 'gold' or 'gold_conflict' in place."""
    for g in golds:
        g["tier"] = "gold"
    for g in golds:
        for o in golds:
            if o is g or abs(o["frame"] - g["frame"]) > window:
                continue
            if rel_dist(o["rel"], g["rel"]) > max_shift:
                g["tier"] = "gold_conflict"
                break


def silver_status(silvers: list[dict], kept_golds: list[dict], window: int, max_shift: float) -> None:
    for s in silvers:
        ok = any(abs(g["frame"] - s["frame"]) <= window and rel_dist(g["rel"], s["rel"]) <= max_shift
                 for g in kept_golds)
        s["tier"] = "silver" if ok else "silver_rejected"


def propagate(between: list[dict], kept_golds: list[dict], detections: list[dict], *, window_span: int,
              max_shift: float) -> list[dict]:
    """between: crops with no label yet (frame, rel unknown). detections: per crop, teacher boxes with
    rel centres and low-threshold flags (frame, rel, box, teacher). Returns new propagated labels."""
    out = []
    golds = sorted(kept_golds, key=lambda g: g["frame"])
    for f1, f2 in zip(golds, golds[1:]):
        span = f2["frame"] - f1["frame"]
        if span <= 0 or span > window_span:
            continue
        for c in between:
            if not (f1["frame"] < c["frame"] < f2["frame"]):
                continue
            t = (c["frame"] - f1["frame"]) / span
            target = (f1["rel"][0] + (f2["rel"][0] - f1["rel"][0]) * t,
                      f1["rel"][1] + (f2["rel"][1] - f1["rel"][1]) * t)
            best = None
            for d in detections:
                if d["frame"] != c["frame"]:
                    continue
                dist = rel_dist(d["rel"], target)
                if dist <= max_shift and (best is None or dist < best[0]):
                    best = (dist, d)
            if best is not None:
                out.append({"frame": c["frame"], "tier": "propagated", "box": best[1]["box"],
                            "teacher": best[1]["teacher"], "rel": best[1]["rel"]})
    return out
