"""P3 steps 10-12: negatives, synthetic positives and the YOLO datasets for the two outfit folds and the final model.

Split (no hand-picked frames): anchors.json gives the two anchor frames. Between them, find the longest run of frames
with no staff-chain presence and split at its middle. Period S = frames before the split (contains the pdf_img_2
anchor, the white shirt). Period H = frames from the split on (contains the pdf_img_1 anchor, the hoodie).
Fold A: train S, validate H. Fold B: train H, validate S. all: everything, for the final model.

Training positives : tier gold, silver (kept) and propagated.
Training negatives : min(ratio x (positives + synthetic), available) negative-track crops of the train period;
                     30% hard (closest to firing while silent), 70% random (seed 0).
Validation         : the real positives of the val period and ALL negative-track crops of the val period
                     (threshold choice uses all of them; see P4 step 2).
Synthetic positives: one per real training positive, pasted onto negative crops of the TRAIN period only (step 11).
Unknown, staff_unlabelled, gold_conflict and silver_rejected crops are never used.

Several videos (--split video --videos NAME NAME ...): each video must be labelled first (steps 3-9 with
--video-name NAME; the name "sample" means the original data/ layout). Crops of all the videos are pooled, crop ids
get a "<video>__" prefix, and each fold validates on one whole video and trains on the others: foldA holds out the
first video, foldB the second, and so on. "all" trains on every video (its val set is the last video).

Outputs: data/dataset/<split>/{foldA,foldB,...,all}/{images,labels}/{train,val} + data.yaml; data/synth/<split>/;
         runs/dataset/<split>/split.json and counts.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.autolabel.synth import load_tag_crops, paste  # noqa: E402
from src.datapaths import data_dir, teachers_dir  # noqa: E402

CFG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
DS = REPO / "data" / "dataset"
SYN = REPO / "data" / "synth"
RUNS = REPO / "runs" / "dataset"
POS_TIERS = {"gold", "silver", "propagated"}


def read_csv(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open(newline="", encoding="utf-8")))


def find_split(anchor_a: int, anchor_b: int, staff_frames: set[int]) -> dict:
    lo, hi = sorted((anchor_a, anchor_b))
    best = (0, lo, lo)
    run_start = None
    for f in range(lo + 1, hi):
        if f in staff_frames:
            if run_start is not None:
                run = (f - run_start, run_start, f)
                if run[0] > best[0]:
                    best = run
                run_start = None
        else:
            if run_start is None:
                run_start = f
    if run_start is not None and hi - run_start > best[0]:
        best = (hi - run_start, run_start, hi)
    length, start, end = best
    if length == 0:
        split = (lo + hi) // 2
        how = "no staff-free run between the anchors: split at the midpoint"
    else:
        split = start + length // 2
        how = f"longest staff-free run {start}..{end} ({length} frames): split at its middle"
    return {"split_frame": split, "how": how, "longest_free_run": [start, end, length]}


def chain_split(pidx: dict, classes: dict, labels: dict, tracks: list[dict]) -> tuple[dict, dict]:
    """Split by staff chain instead of by time. Group "S" and group "H" are just names here.

    Staff chains: sorted by number of positives (desc), each goes to the group with fewer positives so far
    (ties: fewer staff frames). Negative tracks go to the group whose staff chains share most frames with them.
    Other tracks are never used, so their group does not matter.
    """
    chain_of = {t: int(r["chain_id"]) for t, r in classes.items()}
    pos_by_chain: dict[int, int] = defaultdict(int)
    for cid, lr in labels.items():
        if lr["tier"] in POS_TIERS and lr["x1"] != "":
            pos_by_chain[chain_of[int(lr["track_id"])]] += 1
    frames_of: dict[int, set[int]] = defaultdict(set)
    for r in tracks:
        frames_of[int(r["track_id"])].add(int(r["frame"]))
    staff_chains = sorted({chain_of[t] for t, r in classes.items() if r["class"] == "staff"})
    chain_frames = {c: set().union(*(frames_of[t] for t in chain_of if chain_of[t] == c)) for c in staff_chains}
    group_of_chain: dict[int, str] = {}
    tot = {"S": [0, 0], "H": [0, 0]}  # [positives, frames]
    for c in sorted(staff_chains, key=lambda c: (-pos_by_chain[c], c)):
        g = min(("S", "H"), key=lambda g: (tot[g][0], tot[g][1]))
        group_of_chain[c] = g
        tot[g][0] += pos_by_chain[c]
        tot[g][1] += len(chain_frames[c])
    group_frames = {g: set().union(*(chain_frames[c] for c in staff_chains if group_of_chain[c] == g))
                    for g in ("S", "H")}
    group_of_track: dict[int, str] = {}
    for t, r in classes.items():
        if r["class"] == "staff":
            group_of_track[t] = group_of_chain[chain_of[t]]
        else:
            ov = {g: len(frames_of[t] & group_frames[g]) for g in ("S", "H")}
            group_of_track[t] = "S" if ov["S"] >= ov["H"] else "H"
    # Negatives: co-occurrence alone put 99% of them in one group, so balance by crop count instead
    # (whole tracks, largest first, each to the group with fewer negative crops so far).
    n_crops: dict[int, int] = defaultdict(int)
    for r in pidx.values():
        n_crops[int(r["track_id"])] += 1
    neg_tot = {"S": 0, "H": 0}
    for t in sorted((t for t, r in classes.items() if r["class"] == "negative"), key=lambda t: (-n_crops[t], t)):
        g = min(("S", "H"), key=lambda g: neg_tot[g])
        group_of_track[t] = g
        neg_tot[g] += n_crops[t]
    period = {cid: group_of_track[int(r["track_id"])] for cid, r in pidx.items()}
    info = {"how": "by staff chain, balanced on positives; negatives follow the chains they co-occur with most",
            "chains": {str(c): {"group": group_of_chain[c], "positives": pos_by_chain[c],
                                "frames": [min(chain_frames[c]), max(chain_frames[c])]} for c in staff_chains},
            "positives_per_group": {g: tot[g][0] for g in tot},
            "caveat": "both groups mostly show the hoodie outfit: this is not a cross-outfit test"}
    return period, info


def load_video(name: str | None, prefix: str = "") -> dict:
    """One video's labelling outputs, crop ids prefixed. name None = the original data/ layout."""
    data = data_dir(name)
    classes = {int(r["track_id"]): r for r in read_csv(data / "labels" / "track_classes.csv")}
    pidx = {f"{prefix}{r['track_id']}_{r['frame']}": r for r in read_csv(data / "crops_png" / "crops_png_index.csv")}
    return {
        "tracks": read_csv(data / "tracks.csv"),
        "classes": classes,
        "labels": {prefix + r["crop_id"]: r for r in read_csv(data / "labels" / "labels.csv")},
        "pidx": pidx,
        "top": {prefix + r["crop_id"]: r for r in read_csv(teachers_dir(name) / "teacher_top.csv")},
        "png": {cid: data / "crops_png" / f"{r['track_id']}/{r['frame']}.png" for cid, r in pidx.items()},
        "cls": {cid: classes[int(r["track_id"])]["class"] for cid, r in pidx.items()},
    }


def yolo_line(box, ow, oh) -> str:
    x1, y1, x2, y2 = box
    return f"0 {(x1 + x2) / 2 / ow:.6f} {(y1 + y2) / 2 / oh:.6f} {(x2 - x1) / ow:.6f} {(y2 - y1) / oh:.6f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["gap", "midpoint", "chain", "video"], default="gap")
    ap.add_argument("--videos", nargs="+", metavar="NAME",
                    help="--split video only: two or more labelled videos ('sample' = the original data/ layout)")
    ap.add_argument("--folds-only", action="store_true", help="skip the 'all' dataset (used for split comparison)")
    args = ap.parse_args()
    if args.split == "video":
        if not args.videos or len(args.videos) < 2 or len(set(args.videos)) != len(args.videos):
            ap.error("--split video needs two or more different --videos")
        if "sample" in args.videos and data_dir("sample").exists():
            ap.error("data/videos/sample exists, so 'sample' is ambiguous: rename that folder")
    elif args.videos:
        ap.error("--videos needs --split video (the other splits use one video's anchors or chains)")
    global DS, SYN, RUNS
    DS = REPO / "data" / "dataset" / args.split
    SYN = REPO / "data" / "synth" / args.split
    RUNS = REPO / "runs" / "dataset" / args.split
    rng = random.Random(CFG["dataset"]["seed"])

    if args.split == "video":
        tracks, classes = [], {}
        labels, pidx, top, png_of, cls_of, period = {}, {}, {}, {}, {}, {}
        for name in args.videos:
            v = load_video(None if name == "sample" else name, prefix=f"{name}__")
            for d, part in ((labels, "labels"), (pidx, "pidx"), (top, "top"), (png_of, "png"), (cls_of, "cls")):
                d.update(v[part])
            period.update({cid: name for cid in v["pidx"]})
        folds = [(f"fold{chr(ord('A') + i)}", [n for n in args.videos if n != held], held)
                 for i, held in enumerate(args.videos)]
        split_info = {"how": "by video: each fold validates on one whole video and trains on the others",
                      "videos": {n: str(data_dir(None if n == "sample" else n)) for n in args.videos},
                      "folds": {f: {"train": tr, "val": held} for f, tr, held in folds}}
    else:
        v = load_video(None)
        tracks, classes, labels, pidx, top = v["tracks"], v["classes"], v["labels"], v["pidx"], v["top"]
        png_of, cls_of = v["png"], v["cls"]
        folds = [("foldA", ["S"], "H"), ("foldB", ["H"], "S")]

    if args.split in ("gap", "midpoint"):
        anchors = json.loads((REPO / "data" / "anchors" / "anchors.json").read_text(encoding="utf-8"))["anchors"]
        anc = {a["template"]: a["frame"] for a in anchors}
        staff_tracks = {t for t, r in classes.items() if r["class"] == "staff"}
        staff_frames = {int(r["frame"]) for r in tracks if int(r["track_id"]) in staff_tracks}
        if args.split == "gap":
            split_info = find_split(anc["pdf_img_2"], anc["pdf_img_1"], staff_frames)
        else:
            mid = (anc["pdf_img_2"] + anc["pdf_img_1"]) // 2
            split_info = {"split_frame": mid, "how": "midpoint between the two anchors"}
        split = split_info["split_frame"]
        assert anc["pdf_img_2"] < split <= anc["pdf_img_1"], "anchors must fall in different periods"
        period = {cid: ("S" if int(r["frame"]) < split else "H") for cid, r in pidx.items()}
        split_info.update({"S": f"frames < {split} (contains pdf_img_2 anchor at {anc['pdf_img_2']})",
                           "H": f"frames >= {split} (contains pdf_img_1 anchor at {anc['pdf_img_1']})"})
    elif args.split == "chain":
        period, split_info = chain_split(pidx, classes, labels, tracks)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    def tier(cid):
        return labels[cid]["tier"] if cid in labels else "unknown"

    def cls(cid):
        return cls_of[cid]

    def hard_score(cid):
        t = top.get(cid)
        if not t:
            return 0.0
        return max(float(t["yoloe_top"]) / CFG["teachers"]["yoloe"]["operating_threshold"],
                   float(t["sam3_top"]) / CFG["teachers"]["sam3"]["operating_threshold"])

    tag_crops = load_tag_crops(REPO / "data" / "exemplars")
    SYN.mkdir(parents=True, exist_ok=True)

    def make_synth(source_ids: list[str], n: int, tag_tag: str) -> list[tuple[str, str, tuple]]:
        out = []
        pool = list(source_ids)
        rng.shuffle(pool)
        k = 0
        for cid in pool:
            if len(out) >= n:
                break
            ix = pidx[cid]
            img = cv2.imread(str(png_of[cid]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            s = float(ix["scale"])
            x0, y0 = float(ix["crop_x0"]), float(ix["crop_y0"])
            person = ((float(ix["person_x1"]) - x0) * s, (float(ix["person_y1"]) - y0) * s,
                      (float(ix["person_x2"]) - x0) * s, (float(ix["person_y2"]) - y0) * s)
            name = f"{tag_tag}_{k:05d}"
            tag = rng.choice(list(tag_crops.values()))
            new, box, info = paste(img, person, s, tag, rng, width_frame_px=tuple(CFG["synth"]["tag_width_frame_px"]),
                                   width_clip=tuple(CFG["synth"]["tag_width_crop_px_clip"]))
            if info.get("skipped"):
                continue
            cv2.imwrite(str(SYN / f"{name}.png"), new)
            out.append((name, cid, box + (new.shape[1], new.shape[0]), info))
            k += 1
        return out

    def write_split(root: Path, split_name: str, items: list[tuple[str, Path, str, tuple | None, int, int]]):
        img_dir = root / "images" / split_name
        lab_dir = root / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        for name, src, _, box, ow, oh in items:
            shutil.copy2(src, img_dir / f"{name}.png")
            txt = yolo_line(box, ow, oh) if box else ""
            (lab_dir / f"{name}.txt").write_text(txt + ("\n" if txt else ""), encoding="utf-8")

    def build(fold: str, train_p: list[str] | str, val_p: list[str]):
        root = DS / fold
        if root.exists():
            shutil.rmtree(root)
        counts = {}
        for split_name, per in (("train", train_p), ("val", val_p)):
            items = []
            pos_ids = [c for c in labels if tier(c) in POS_TIERS and (per == "ALL" or period[c] in per)]
            neg_ids = [c for c in pidx if cls(c) == "negative" and (per == "ALL" or period[c] in per)]
            for cid in pos_ids:
                lr = labels[cid]
                if lr["x1"] == "":
                    continue
                box = tuple(float(lr[k]) for k in ("x1", "y1", "x2", "y2"))
                src = png_of[cid]
                ow, oh = int(pidx[cid]["out_w"]), int(pidx[cid]["out_h"])
                items.append((f"pos_{cid}", src, "pos", box, ow, oh))
            if split_name == "train":
                n_pos = len(items)
                n_neg_target = min(CFG["negatives"]["ratio_to_positives"] * (2 * n_pos), len(neg_ids))
                hard_n = int(round(n_neg_target * CFG["negatives"]["hard_fraction"]))
                hard = sorted(neg_ids, key=hard_score, reverse=True)[:hard_n]
                rest = [c for c in neg_ids if c not in set(hard)]
                rng.shuffle(rest)
                neg_pick = hard + rest[:max(0, n_neg_target - len(hard))]
                synth = make_synth(neg_ids, n_pos, f"syn_{fold}")
                synth_items = [(n, SYN / f"{n}.png", "syn", b[:4], b[4], b[5]) for n, cid, b, _ in synth]
                items += synth_items
                counts["synthetic"] = len(synth_items)
                counts["hard_negatives"] = len(hard)
            else:
                neg_pick = neg_ids
            for cid in neg_pick:
                ow, oh = int(pidx[cid]["out_w"]), int(pidx[cid]["out_h"])
                items.append((f"neg_{cid}", png_of[cid], "neg", None, ow, oh))
            write_split(root, split_name, items)
            counts[split_name] = {"positives": sum(1 for i in items if i[2] == "pos"),
                                  "synthetic": sum(1 for i in items if i[2] == "syn"),
                                  "negatives": sum(1 for i in items if i[2] == "neg")}
        (root / "data.yaml").write_text(
            f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: tag\n", encoding="utf-8")
        return counts

    report = {"split": split_info}
    for fold, train_p, val_p in folds:
        report[fold] = build(fold, train_p, [val_p])
    if not args.folds_only:
        report["all"] = build("all", "ALL", [folds[-1][2] if args.split == "video" else "H"])
    (RUNS / "counts.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
