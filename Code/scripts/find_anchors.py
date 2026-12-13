"""Find the anchor frames by template matching, then map them to tracks (P1 step 3).

Each exemplar is searched in every frame, in grayscale, with cv2.matchTemplate
(TM_CCOEFF_NORMED), over scales 0.6 to 1.4 and rotations 0 and 180 degrees.
Rotation 180 is an addition to the playbook: the spec says pdf_img_2 is upside down,
so both rotations are searched and both are reported.

For each exemplar's best match:
  - the anchor track is the track whose box has the highest IoU with the match rectangle
    in that frame;
  - known negatives are the other tracks active within +-window frames of the anchor frame.
    A negative is flagged suspect_same_person if it overlaps the anchor track with IoU > same-iou
    in a shared frame, or if its box comes within near-ratio anchor-box heights of the anchor box
    within +-near-frames (an ID switch may split the staff member's track; the anchor track can
    be very short). Suspect tracks are kept out of known_negative_track_ids.

Scores below the threshold are reported as they are. Nothing is forced.

Outputs:
  data/anchors/match_scores.csv   best score per frame, exemplar and rotation
  data/anchors/anchors.json       anchors, anchor tracks, known negatives, settings
  docs/figures/p1_anchor_*.jpg    the anchor frame and the matched region (for review)

Run from the project folder:
  python scripts/find_anchors.py --video "D:\\3. Learning AI\\Specifications\\sample.mp4"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.autolabel.consensus import iou  # noqa: E402
from src.datapaths import add_video_name_arg, data_dir  # noqa: E402

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)


def load_tracks(path: Path) -> tuple[dict, dict]:
    by_frame: dict[int, list[tuple[int, tuple]]] = defaultdict(list)
    by_track: dict[int, dict[int, tuple]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            tid = int(row["track_id"])
            box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            by_frame[fr].append((tid, box))
            by_track[tid][fr] = box
    return by_frame, by_track


def build_variants(templates: list[tuple[str, np.ndarray]], scales: list[float],
                   rotations: list[int]) -> list[dict]:
    variants = []
    for name, img in templates:
        for rot in rotations:
            base = cv2.rotate(img, cv2.ROTATE_180) if rot == 180 else img
            for s in scales:
                interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
                t = cv2.resize(base, None, fx=s, fy=s, interpolation=interp)
                variants.append({"name": name, "rot": rot, "scale": round(s, 3), "img": t})
    return variants


def search(video: Path, variants: list[dict]) -> tuple[list[dict], dict, int]:
    """Return per-frame best rows, the best (name, rot) match with its colour frame, and frame count."""
    cap = cv2.VideoCapture(str(video))
    rows: list[dict] = []
    best: dict[tuple[str, int], dict] = {}
    frame_idx = -1
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frame_idx += 1
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        fh, fw = gray.shape
        frame_best: dict[tuple[str, int], dict] = {}
        for v in variants:
            th, tw = v["img"].shape
            if th > fh or tw > fw:
                continue
            res = cv2.matchTemplate(gray, v["img"], cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            key = (v["name"], v["rot"])
            cur = frame_best.get(key)
            if cur is None or mx > cur["score"]:
                frame_best[key] = {"score": float(mx), "x": int(loc[0]), "y": int(loc[1]),
                                   "w": tw, "h": th, "scale": v["scale"]}
        for (name, rot), d in frame_best.items():
            rows.append({"frame": frame_idx, "template": name, "rotation": rot, **d})
            key = (name, rot)
            if key not in best or d["score"] > best[key]["score"]:
                best[key] = {**d, "frame": frame_idx, "rotation": rot, "frame_bgr": bgr.copy()}
    cap.release()
    return rows, best, frame_idx + 1


def negatives_for(anchor_tid: int, anchor_frame: int, anchor_box: tuple, window: int,
                  same_iou: float, near_frames: int, near_ratio: float,
                  by_track: dict) -> list[dict]:
    """Other tracks active within +-window frames, each checked for being the staff member again.
    A track is suspect when (a) it overlaps the anchor track with IoU > same_iou in a shared
    frame, or (b) within +-near_frames of the anchor frame its box centre is within
    near_ratio anchor-box heights of the anchor box centre (a fragment of the same person)."""
    a_boxes = by_track.get(anchor_tid, {})
    ax = (anchor_box[0] + anchor_box[2]) / 2
    ay = (anchor_box[1] + anchor_box[3]) / 2
    ah = anchor_box[3] - anchor_box[1]
    out = []
    for tid, frames in by_track.items():
        if tid == anchor_tid:
            continue
        in_win = sorted(f for f in frames if abs(f - anchor_frame) <= window)
        if not in_win:
            continue
        max_iou = 0.0
        for f in in_win:
            if f in a_boxes:
                max_iou = max(max_iou, iou(frames[f], a_boxes[f]))
        min_ratio = None
        for f in in_win:
            if abs(f - anchor_frame) <= near_frames:
                b = frames[f]
                d = (((b[0] + b[2]) / 2 - ax) ** 2 + ((b[1] + b[3]) / 2 - ay) ** 2) ** 0.5 / ah
                min_ratio = d if min_ratio is None else min(min_ratio, d)
        near = min_ratio is not None and min_ratio <= near_ratio
        out.append({
            "track_id": tid,
            "frames_in_window": len(in_win),
            "first": in_win[0],
            "last": in_win[-1],
            "max_iou_with_anchor_track": round(max_iou, 3),
            "min_centre_dist_in_anchor_heights_near": None if min_ratio is None else round(min_ratio, 3),
            "suspect_same_person": max_iou > same_iou or near,
        })
    return out


def draw_and_save(best: dict, anchor_box: tuple | None, name: str, fig_dir: Path,
                  threshold: float) -> tuple[str, str]:
    frame = best["frame_bgr"]
    x, y, w, h = best["x"], best["y"], best["w"], best["h"]
    annotated = frame.copy()
    cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), GREEN, 2)
    if anchor_box is not None:
        bx1, by1, bx2, by2 = (int(round(v)) for v in anchor_box)
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), YELLOW, 2)
    label = (f"{name} rot={best['rotation']} s={best['scale']} score={best['score']:.3f} "
             f"frame={best['frame']} {'PASS' if best['score'] >= threshold else 'BELOW'}")
    cv2.putText(annotated, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(annotated, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    fig_dir.mkdir(parents=True, exist_ok=True)
    frame_path = fig_dir / f"p1_anchor_{name}_frame{best['frame']}.jpg"
    cv2.imwrite(str(frame_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])

    x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    match = frame[max(0, y):y2, max(0, x):x2]
    match_big = cv2.resize(match, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    match_path = fig_dir / f"p1_anchor_{name}_match_x3.jpg"
    cv2.imwrite(str(match_path), match_big, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return str(frame_path.relative_to(REPO)), str(match_path.relative_to(REPO))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--tracks", type=Path, default=None, help="default: data/tracks.csv (see --video-name)")
    ap.add_argument("--templates", nargs="+", type=Path,
                    default=[REPO / "data" / "exemplars" / "pdf_img_1.png",
                             REPO / "data" / "exemplars" / "pdf_img_2.png"])
    ap.add_argument("--scale-min", type=float, default=0.6)
    ap.add_argument("--scale-max", type=float, default=1.4)
    ap.add_argument("--scale-step", type=float, default=0.05)
    ap.add_argument("--rotations", default="0,180")
    ap.add_argument("--window", type=int, default=50, help="+- frames for known negatives")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--same-iou", type=float, default=0.3)
    ap.add_argument("--near-frames", type=int, default=10)
    ap.add_argument("--near-ratio", type=float, default=1.0,
                    help="centre distance in anchor-box heights for the nearby-fragment check")
    ap.add_argument("--out", type=Path, default=None, help="default: data/anchors (see --video-name)")
    ap.add_argument("--fig-dir", type=Path, default=None,
                    help="default: docs/figures, or data/videos/<name>/anchors/figures with --video-name")
    add_video_name_arg(ap)
    args = ap.parse_args()
    args.tracks = args.tracks or data_dir(args.video_name) / "tracks.csv"
    args.out = args.out or data_dir(args.video_name) / "anchors"
    args.fig_dir = args.fig_dir or (args.out / "figures" if args.video_name else REPO / "docs" / "figures")

    rotations = [int(r) for r in args.rotations.split(",")]
    if any(r not in (0, 180) for r in rotations):
        raise SystemExit("rotations must be 0 and/or 180")
    n_steps = int(round((args.scale_max - args.scale_min) / args.scale_step)) + 1
    scales = [round(args.scale_min + i * args.scale_step, 3) for i in range(n_steps)]

    templates = []
    for p in args.templates:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise SystemExit(f"cannot read template {p}")
        templates.append((p.stem, img))
    variants = build_variants(templates, scales, rotations)

    rows, best, n_frames = search(args.video, variants)
    by_frame, by_track = load_tracks(args.tracks)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "match_scores.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["frame", "template", "rotation", "score", "x", "y", "w", "h", "scale"])
        wr.writeheader()
        wr.writerows(rows)

    anchors = []
    for name, _ in templates:
        per_rot = {rot: best[(name, rot)] for rot in rotations if (name, rot) in best}
        if not per_rot:
            continue
        top = max(per_rot.values(), key=lambda d: d["score"])
        rect = (top["x"], top["y"], top["x"] + top["w"], top["y"] + top["h"])
        candidates = by_frame.get(top["frame"], [])
        anchor_tid, anchor_iou, anchor_box = None, 0.0, None
        for tid, box in candidates:
            v = iou(rect, box)
            if v > anchor_iou:
                anchor_tid, anchor_iou, anchor_box = tid, v, box
        negs = negatives_for(anchor_tid, top["frame"], anchor_box, args.window, args.same_iou,
                             args.near_frames, args.near_ratio, by_track) \
            if anchor_tid is not None else []
        frame_img, match_img = draw_and_save(top, anchor_box, name, args.fig_dir, args.threshold)
        anchors.append({
            "template": name,
            "score": round(top["score"], 4),
            "passes_threshold": top["score"] >= args.threshold,
            "frame": top["frame"],
            "rotation": top["rotation"],
            "scale": top["scale"],
            "rect_xyxy": [rect[0], rect[1], rect[2], rect[3]],
            "best_per_rotation": {str(rot): {"score": round(d["score"], 4), "frame": d["frame"],
                                             "scale": d["scale"], "x": d["x"], "y": d["y"]}
                                  for rot, d in per_rot.items()},
            "anchor_track_id": anchor_tid,
            "anchor_track_iou": round(anchor_iou, 3),
            "anchor_track_box": list(anchor_box) if anchor_box else None,
            "known_negatives": negs,
            "known_negative_track_ids": [n["track_id"] for n in negs if not n["suspect_same_person"]],
            "suspect_same_person_track_ids": [n["track_id"] for n in negs if n["suspect_same_person"]],
            "frame_image": frame_img,
            "match_image": match_img,
        })

    result = {
        "video": str(args.video),
        "frames_searched": n_frames,
        "threshold": args.threshold,
        "settings": {
            "method": "cv2.matchTemplate TM_CCOEFF_NORMED, grayscale",
            "scales": scales,
            "rotations": rotations,
            "window_frames": args.window,
            "same_person_iou": args.same_iou,
        },
        "anchors": anchors,
    }
    (args.out / "anchors.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for a in anchors:
        print(f"{a['template']}: score={a['score']} frame={a['frame']} rot={a['rotation']} "
              f"scale={a['scale']} rect={a['rect_xyxy']} anchor_track={a['anchor_track_id']} "
              f"iou={a['anchor_track_iou']} negatives={len(a['known_negatives'])} "
              f"pass={a['passes_threshold']}")
        for rot, d in a["best_per_rotation"].items():
            print(f"    rot {rot}: score={d['score']} frame={d['frame']} scale={d['scale']}")


if __name__ == "__main__":
    main()
