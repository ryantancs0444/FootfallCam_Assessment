"""P5: turn per-track tag scores into staff visibility and output rows (pure Python, no models).

A track is a tracked person. Its frames come from the person tracker; its scores are the
tag model's best confidence in that person's crop (0.0 when no tag is found).
Any number of tracks can be staff in the same frame: nothing here picks "the" staff member.
"""
from __future__ import annotations

from src.autolabel.consensus import iou
from src.decision.hysteresis import tag_visible_per_frame

SHARED_TAG_IOU = 0.5  # two tag boxes this close in one frame are the same physical tag


def _owner_key(box, tbox):
    """Sort key: a person whose own (unpadded) box holds the tag centre first, then the nearest box centre."""
    cx, cy = (tbox[0] + tbox[2]) / 2, (tbox[1] + tbox[3]) / 2
    inside = box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
    bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (not inside, (cx - bx) ** 2 + (cy - by) ** 2)


def resolve_shared_tags(row: dict, iou_min: float = SHARED_TAG_IOU) -> dict:
    """row: {track_id: (person_box, score, tag_box_or_None)} for one frame.
    The padded crop of one person can reach a neighbour's tag. When several tracks found the same tag
    (tag boxes with IoU >= iou_min), only its owner keeps it: the track whose own box contains the tag
    centre (ties: nearest box centre). The others get score 0.0 and no tag box in that frame."""
    out = dict(row)
    ids = sorted((t for t, (_, _, tb) in row.items() if tb is not None), key=lambda t: -row[t][1])
    for i, t in enumerate(ids):
        if out[t][2] is None:
            continue
        group = [t] + [u for u in ids[i + 1:] if out[u][2] is not None and iou(row[t][2], row[u][2]) >= iou_min]
        if len(group) < 2:
            continue
        owner = min(group, key=lambda u: _owner_key(row[u][0], row[u][2]))
        for u in group:
            if u != owner:
                out[u] = (row[u][0], 0.0, None)
    return out


def visibility(track_obs: dict, t_high: float, t_low: float,
               link_window: int, max_gap: int) -> dict:
    """track_obs: {track_id: [(frame, (x1, y1, x2, y2), tag_score), ...]}, frames ascending.
    Returns {track_id: {frame: bool}} using K2 for each track on its own."""
    out = {}
    for tid, obs in track_obs.items():
        frames = [f for f, _, _ in obs]
        scores = [s for _, _, s in obs]
        out[tid] = tag_visible_per_frame(frames, scores, t_high, t_low, link_window, max_gap)
    return out


def _runs(frames_true: list[int]) -> list[tuple[int, int, int]]:
    """Consecutive frame numbers -> (start, end, n_frames) runs. Input must be ascending."""
    runs = []
    for f in frames_true:
        if runs and f == runs[-1][1] + 1:
            runs[-1][1] = f
            runs[-1][2] += 1
        else:
            runs.append([f, f, 1])
    return [tuple(r) for r in runs]


def build_rows(n_frames: int, fps: float, track_obs: dict, visible: dict):
    """Returns (frame_rows, staff_rows).

    frame_rows: one dict per frame 0..n_frames-1 (frame_summary.csv).
    staff_rows: one dict per staff track per frame (frames.csv). A frame with no staff
    gets one row with staff_present=0, staff_count=0 and empty person fields."""
    by_frame: dict[int, list] = {}
    for tid, obs in track_obs.items():
        for f, box, s in obs:
            by_frame.setdefault(f, []).append((tid, box, s))

    frame_rows, staff_rows = [], []
    for f in range(n_frames):
        t = round(f / fps, 3) if fps else 0.0
        staff = sorted(
            [(tid, box, s) for tid, box, s in by_frame.get(f, [])
             if visible.get(tid, {}).get(f, False)],
            key=lambda item: item[0],
        )
        ids = [tid for tid, _, _ in staff]
        centres = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) for _, box, _ in staff]
        frame_rows.append({
            "frame": f, "time_s": t, "staff_present": int(len(staff) >= 1),
            "staff_count": len(staff),
            "track_ids": ";".join(str(i) for i in ids),
            "xs": ";".join(f"{x:.1f}" for x, _ in centres),
            "ys": ";".join(f"{y:.1f}" for _, y in centres),
        })
        if not staff:
            staff_rows.append({
                "frame": f, "time_s": t, "staff_present": 0, "staff_count": 0,
                "track_id": "", "x": "", "y": "", "x1": "", "y1": "", "x2": "", "y2": "",
                "tag_score": "",
            })
        for (tid, box, s), (x, y) in zip(staff, centres):
            staff_rows.append({
                "frame": f, "time_s": t, "staff_present": 1, "staff_count": len(staff),
                "track_id": tid, "x": round(x, 1), "y": round(y, 1),
                "x1": round(box[0], 1), "y1": round(box[1], 1),
                "x2": round(box[2], 1), "y2": round(box[3], 1),
                "tag_score": round(s, 4),
            })
    return frame_rows, staff_rows


def build_segments(frame_rows: list[dict], visible: dict, fps: float) -> list[dict]:
    """scope=any: runs where at least one staff is present. scope=track: runs per track."""
    rows = []

    def add(scope, tid, runs):
        for start, end, n in runs:
            rows.append({"scope": scope, "track_id": tid, "start_frame": start,
                         "end_frame": end,
                         "start_s": round(start / fps, 3) if fps else 0.0,
                         "end_s": round(end / fps, 3) if fps else 0.0,
                         "n_frames": n})

    add("any", "", _runs([r["frame"] for r in frame_rows if r["staff_present"]]))
    for tid in sorted(visible):
        add("track", tid, _runs(sorted(f for f, ok in visible[tid].items() if ok)))
    return rows
