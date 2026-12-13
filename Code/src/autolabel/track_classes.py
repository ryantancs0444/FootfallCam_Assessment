"""P3 step 8: track classes. Never assumes one staff member.

  staff     : any track in a chain (stitched group) that has at least 1 GOLD crop. Several chains may overlap in time.
  negative  : not staff, not stitched to a staff track, shares >= 1 frame with a staff track (a different person
              in that moment), and teacher-silent on EVERY crop (YOLOE top < 0.25 and SAM 3 top < 0.50).
  unknown   : everything else. Never used as training positives or negatives; kept for the P6 audit.

Caveat (write-up): teacher silence makes negatives partly circular. Hard negatives and synthetic tags reduce this.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path


class UnionFind:
    def __init__(self):
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def chains_from_stitches(stitches: list[dict], all_tracks: list[int]) -> dict[int, int]:
    """track_id -> chain_id (the smallest track id in its chain)."""
    uf = UnionFind()
    for t in all_tracks:
        uf.find(t)
    for s in stitches:
        uf.union(int(s["a"]), int(s["b"]))
    return {t: uf.find(t) for t in all_tracks}


def track_frames(tracks_csv: Path) -> dict[int, set[int]]:
    out: dict[int, set[int]] = defaultdict(set)
    with tracks_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[int(r["track_id"])].add(int(r["frame"]))
    return dict(out)


def classify(frames: dict[int, set[int]], chain_of: dict[int, int], gold_crops_by_track: dict[int, int],
             crop_teacher_max: dict[int, tuple[float, float]], yoloe_below: float, sam3_below: float) -> list[dict]:
    """Return one row per track with its class and the reason.

    gold_crops_by_track:  track -> number of gold crops (from labels.py, before temporal checks)
    crop_teacher_max:     track -> (max YOLOE score over its crops, max SAM 3 score over its crops)
    """
    chain_gold: dict[int, int] = defaultdict(int)
    for t, n in gold_crops_by_track.items():
        chain_gold[chain_of[t]] += n
    staff_chain = {c for c, n in chain_gold.items() if n > 0}
    staff_tracks = {t for t in chain_of if chain_of[t] in staff_chain}
    staff_frames: set[int] = set()
    for t in staff_tracks:
        staff_frames |= frames.get(t, set())

    rows = []
    for t in sorted(chain_of):
        f = frames.get(t, set())
        n_gold = gold_crops_by_track.get(t, 0)
        ymax, smax = crop_teacher_max.get(t, (0.0, 0.0))
        cooc = len(f & staff_frames) if t not in staff_tracks else 0
        if t in staff_tracks:
            cls, reason = "staff", f"chain {chain_of[t]} has {chain_gold[chain_of[t]]} gold crop(s)"
        elif chain_of[t] in staff_chain:
            cls, reason = "staff", "stitched into a staff chain"
        elif cooc >= 1 and ymax < yoloe_below and smax < sam3_below:
            cls, reason = "negative", "co-occurs with a staff track and teacher-silent on all crops"
        elif cooc == 0:
            cls, reason = "unknown", "no shared frame with a staff track"
        else:
            cls, reason = "unknown", "co-occurs with staff but a teacher fires on one of its crops"
        rows.append({"track_id": t, "chain_id": chain_of[t], "class": cls, "reason": reason,
                     "n_crops": None, "n_gold": n_gold, "first_frame": min(f) if f else "",
                     "last_frame": max(f) if f else "", "cooccur_staff_frames": cooc,
                     "yoloe_max": round(ymax, 4), "sam3_max": round(smax, 4)})
    return rows


def summary(rows: list[dict], staff_frames_per_frame: dict[int, int]) -> dict:
    by = defaultdict(int)
    for r in rows:
        by[r["class"]] += 1
    chains = {r["chain_id"] for r in rows if r["class"] == "staff"}
    single_gold = [r["track_id"] for r in rows if r["class"] == "staff" and r["n_gold"] == 1]
    return {"tracks_by_class": dict(by), "staff_chains": len(chains),
            "staff_tracks_with_single_gold": single_gold,
            "max_staff_tracks_at_once": max(staff_frames_per_frame.values(), default=0)}
