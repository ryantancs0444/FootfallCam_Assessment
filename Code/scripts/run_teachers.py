"""P3 step 2: run the two kept teachers on every lossless PNG crop, in one background process.

  YOLOE: one prompted instance per prompt (pdf_img_1, pdf_img_2), embeddings computed once.
  SAM 3: exemplar-canvas variant only (pdf_img_1, pdf_img_2). No text prompt.

Outputs (runs/teachers/)
  yoloe.csv, sam3.csv          crop_id,track_id,frame,teacher,variant,rank,score,x1,y1,x2,y2 (crop px, top 10 per variant)
  teacher_top.csv              one row per crop: best YOLOE and best SAM 3 over their variants
  yoloe_done.txt, sam3_done.txt  finished crop ids (resume: finished crops are skipped on restart)
  timing.json, run.log         seconds per teacher (model load excluded); a rate line every 100 crops

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\run_teachers.py                # full run (use Start-Process or run in background)
  add --video-name NAME for another video, --resume after a stop, --limit N for a short test
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.datapaths import add_video_name_arg, data_dir, teachers_dir  # noqa: E402
from src.teachers.common import load_exemplars  # noqa: E402

OUT = REPO / "runs" / "teachers"
CFG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
YCFG = CFG["teachers"]["yoloe"]
SCFG = CFG["teachers"]["sam3"]
ROW_FIELDS = ["crop_id", "track_id", "frame", "teacher", "variant", "rank", "score", "x1", "y1", "x2", "y2"]
FLUSH_EVERY = 50
LOG_EVERY = 100


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)


def load_items(video_name: str | None = None) -> list[dict]:
    """Crops as dicts with crop_id, track_id, frame and bgr (loaded from the PNG files)."""
    png = data_dir(video_name) / "crops_png"
    rows = list(csv.DictReader((png / "crops_png_index.csv").open(encoding="utf-8")))
    items = []
    for r in rows:
        bgr = cv2.imread(str(png / r["png_path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read {r['png_path']}")
        items.append({"crop_id": f"{r['track_id']}_{r['frame']}", "track_id": int(r["track_id"]),
                      "frame": int(r["frame"]), "bgr": bgr})
    return items


def done_set(path: Path) -> set[str]:
    return set(path.read_text(encoding="utf-8").split()) if path.exists() else set()


class RowWriter:
    """Append rows to a CSV, flushing and recording finished crops every FLUSH_EVERY crops."""

    def __init__(self, name: str, resume: bool):
        self.csv_path = OUT / f"{name}.csv"
        self.done_path = OUT / f"{name}_done.txt"
        self.pending_rows: list[dict] = []
        self.pending_done: list[str] = []
        if not resume:
            for p in (self.csv_path, self.done_path):
                if p.exists():
                    p.unlink()
        new = not self.csv_path.exists()
        self.f = self.csv_path.open("a", newline="", encoding="utf-8")
        self.wr = csv.DictWriter(self.f, fieldnames=ROW_FIELDS)
        if new:
            self.wr.writeheader()
        self.done = done_set(self.done_path)

    def add(self, crop_id: str, rows: list[dict]) -> None:
        self.pending_rows.extend(rows)
        self.pending_done.append(crop_id)
        if len(self.pending_done) >= FLUSH_EVERY:
            self.flush()

    def flush(self) -> None:
        if not self.pending_done:
            return
        self.wr.writerows(self.pending_rows)
        self.f.flush()
        with self.done_path.open("a", encoding="utf-8") as d:
            d.write("\n".join(self.pending_done) + "\n")
        self.done.update(self.pending_done)
        self.pending_rows.clear()
        self.pending_done.clear()

    def close(self) -> None:
        self.flush()
        self.f.close()


def row(crop_id, it, teacher, variant, rank, score, box):
    return {"crop_id": crop_id, "track_id": it["track_id"], "frame": it["frame"], "teacher": teacher,
            "variant": variant, "rank": rank, "score": round(score, 4),
            "x1": round(box[0], 2), "y1": round(box[1], 2), "x2": round(box[2], 2), "y2": round(box[3], 2)}


def run_yoloe(items: list[dict], exemplars: dict, device: str, resume: bool, timing: dict) -> None:
    from src.teachers.yoloe_vp import make_prompted_yoloe, score_crop

    t_load = time.perf_counter()
    models = {p: make_prompted_yoloe(YCFG["weights"], exemplars[p], device) for p in YCFG["prompts"]}
    log(f"yoloe: {len(models)} prompted instances loaded in {time.perf_counter() - t_load:.1f} s")
    writer = RowWriter("yoloe", resume)
    todo = [it for it in items if it["crop_id"] not in writer.done]
    log(f"yoloe: {len(todo)} crops to do ({len(items) - len(todo)} already done)")
    spent = 0.0
    for k, it in enumerate(todo, 1):
        t0 = time.perf_counter()
        rows = []
        for p, m in models.items():
            for rank, (s, box) in enumerate(score_crop(m, it["bgr"], device, conf=YCFG["conf"],
                                                       iou=YCFG["iou"], max_det=YCFG["max_det"]), 1):
                rows.append(row(it["crop_id"], it, "yoloe", p, rank, s, box))
        spent += time.perf_counter() - t0
        writer.add(it["crop_id"], rows)
        if k % LOG_EVERY == 0:
            rate = spent / k
            log(f"yoloe: {k}/{len(todo)} crops, {rate:.3f} s/crop, ETA {rate * (len(todo) - k) / 60:.1f} min")
    writer.close()
    timing["yoloe"] = {"seconds": round(spent, 1), "crops_this_run": len(todo),
                       "sec_per_crop": round(spent / max(1, len(todo)), 4)}
    del models
    gc.collect()
    torch.cuda.empty_cache()
    log(f"yoloe: done, {spent:.1f} s in scoring")


def run_sam3(items: list[dict], exemplars: dict, device: str, resume: bool, timing: dict) -> None:
    from src.teachers.sam3 import exemplar_scores, load_sam3

    t_load = time.perf_counter()
    proc, model = load_sam3(device)
    log(f"sam3: model loaded in {time.perf_counter() - t_load:.1f} s")
    writer = RowWriter("sam3", resume)
    todo = [it for it in items if it["crop_id"] not in writer.done]
    log(f"sam3: {len(todo)} crops to do ({len(items) - len(todo)} already done)")
    spent = 0.0
    for k, it in enumerate(todo, 1):
        t0 = time.perf_counter()
        rows = []
        for p in SCFG["exemplars"]:
            for rank, (s, box) in enumerate(exemplar_scores(proc, model, it["bgr"], exemplars[p], device,
                                                            keep_top=SCFG["keep_top"]), 1):
                rows.append(row(it["crop_id"], it, "sam3", p, rank, s, box))
        spent += time.perf_counter() - t0
        writer.add(it["crop_id"], rows)
        if k % LOG_EVERY == 0:
            rate = spent / k
            log(f"sam3: {k}/{len(todo)} crops, {rate:.3f} s/crop, ETA {rate * (len(todo) - k) / 60:.1f} min")
    writer.close()
    timing["sam3"] = {"seconds": round(spent, 1), "crops_this_run": len(todo),
                      "sec_per_crop": round(spent / max(1, len(todo)), 4)}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"sam3: done, {spent:.1f} s in scoring")


def write_top(items: list[dict]) -> None:
    """teacher_top.csv: one row per crop, best detection per teacher over its variants (0.0 and empty box if none)."""
    best: dict[str, dict[str, tuple]] = {}
    for name in ("yoloe", "sam3"):
        path = OUT / f"{name}.csv"
        if not path.exists():
            continue
        for r in csv.DictReader(path.open(encoding="utf-8")):
            b = best.setdefault(r["crop_id"], {})
            s = float(r["score"])
            if name not in b or s > b[name][0]:
                b[name] = (s, r["variant"], float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
    with (OUT / "teacher_top.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["crop_id", "track_id", "frame",
                     "yoloe_top", "yoloe_variant", "yoloe_x1", "yoloe_y1", "yoloe_x2", "yoloe_y2",
                     "sam3_top", "sam3_variant", "sam3_x1", "sam3_y1", "sam3_x2", "sam3_y2"])
        for it in items:
            b = best.get(it["crop_id"], {})
            cells = [it["crop_id"], it["track_id"], it["frame"]]
            for name in ("yoloe", "sam3"):
                if name in b:
                    s, v, x1, y1, x2, y2 = b[name]
                    cells += [round(s, 4), v, round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                else:
                    cells += [0.0, "", "", "", "", ""]
            wr.writerow(cells)
    log("teacher_top.csv written")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--teachers", default="yoloe,sam3")
    ap.add_argument("--resume", action="store_true")
    add_video_name_arg(ap)
    args = ap.parse_args()
    global OUT
    OUT = teachers_dir(args.video_name)
    OUT.mkdir(parents=True, exist_ok=True)
    exemplars = load_exemplars()
    items = load_items(args.video_name)
    if args.limit:
        items = items[:args.limit]
    log(f"{len(items)} crops; device {args.device}; torch {torch.__version__}, cuda {torch.cuda.is_available()}")

    timing_path = OUT / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if (args.resume and timing_path.exists()) else {}
    names = [t.strip() for t in args.teachers.split(",")]
    if "yoloe" in names:
        run_yoloe(items, exemplars, args.device, args.resume, timing)
    if "sam3" in names:
        run_sam3(items, exemplars, args.device, args.resume, timing)
    timing["crops_total"] = len(items)
    timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    write_top(items)
    log("all teachers finished")


if __name__ == "__main__":
    main()
