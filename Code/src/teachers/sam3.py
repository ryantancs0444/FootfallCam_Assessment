"""T5: SAM 3 (facebook/sam3, FP16), two variants.

(a) sam3_text: text prompt "name badge" on the person crop.
(b) sam3_exemplar: side-by-side canvas. Left = exemplar image with its tag box as a positive box prompt,
    right = person crop. Only detections whose centre falls in the right half are kept, mapped back to crop pixels.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

from src.teachers.common import keep_top

MODEL = "facebook/sam3"
TEXT = "name badge"


def _load(device: str):
    from transformers import Sam3Model, Sam3Processor

    proc = Sam3Processor.from_pretrained(MODEL)
    model = Sam3Model.from_pretrained(MODEL, torch_dtype=torch.float16).to(device).eval()
    return proc, model


def _to_device(inputs, device: str):
    out = {}
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            out[k] = v
        elif v.is_floating_point():
            out[k] = v.to(device=device, dtype=torch.float16)
        else:
            out[k] = v.to(device)
    return out


def _detections(proc, outputs, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    res = proc.post_process_object_detection(outputs, threshold=0.0, target_sizes=[(h, w)])[0]
    boxes = res["boxes"].float().cpu().numpy().reshape(-1, 4)
    scores = res["scores"].float().cpu().numpy().reshape(-1)
    return boxes, scores


def run(items: list[dict], device: str, exemplars: dict[str, dict]) -> list[dict]:
    proc, model = _load(device)
    rows: list[dict] = []

    for it in items:
        bgr = it["bgr"]
        h, w = bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        # (a) text prompt
        inputs = _to_device(proc(images=pil, text=TEXT, return_tensors="pt"), device)
        with torch.no_grad():
            outputs = model(**inputs)
        boxes, scores = _detections(proc, outputs, h, w)
        dets = [{"crop_id": it["crop_id"], "variant": "text", "score": float(s),
                 "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3])}
                for b, s in zip(boxes, scores)]
        rows.extend(keep_top(dets, 10))

        # (b) exemplar box prompts on a side-by-side canvas
        for name, ex in exemplars.items():
            fh, fw = ex["bgr"].shape[:2]
            ch_ = max(fh, h)
            canvas = np.zeros((ch_, fw + w, 3), dtype=np.uint8)
            canvas[:fh, :fw] = ex["bgr"]
            canvas[:h, fw:] = bgr
            x1, y1, x2, y2 = ex["box"]
            cpil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            inputs = _to_device(
                proc(images=cpil, input_boxes=[[[x1, y1, x2, y2]]], input_boxes_labels=[[1]],
                     return_tensors="pt"),
                device,
            )
            with torch.no_grad():
                outputs = model(**inputs)
            boxes, scores = _detections(proc, outputs, ch_, fw + w)
            dets = []
            for b, s in zip(boxes, scores):
                cx = (b[0] + b[2]) / 2.0
                if cx < fw:  # centre in the exemplar half: discard
                    continue
                dets.append({"crop_id": it["crop_id"], "variant": name, "score": float(s),
                             "x1": float(b[0] - fw), "y1": float(b[1]),
                             "x2": float(b[2] - fw), "y2": float(b[3])})
            rows.extend(keep_top(dets, 10))
    return rows


# ---- P3 additions. run() above is unchanged.

def load_sam3(device: str):
    """Processor and FP16 model, loaded once. Returns (processor, model)."""
    return _load(device)


def exemplar_scores(proc, model, bgr: np.ndarray, ex: dict, device: str, keep_top: int = 10) -> list[tuple[float, tuple[float, float, float, float]]]:
    """Exemplar-canvas variant for one crop and one exemplar (same canvas logic as run()).
    Returns the top detections whose centre lies in the crop half, in crop pixels, highest score first."""
    h, w = bgr.shape[:2]
    fh, fw = ex["bgr"].shape[:2]
    ch_ = max(fh, h)
    canvas = np.zeros((ch_, fw + w, 3), dtype=np.uint8)
    canvas[:fh, :fw] = ex["bgr"]
    canvas[:h, fw:] = bgr
    x1, y1, x2, y2 = ex["box"]
    cpil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    inputs = _to_device(
        proc(images=cpil, input_boxes=[[[x1, y1, x2, y2]]], input_boxes_labels=[[1]], return_tensors="pt"),
        device,
    )
    with torch.no_grad():
        outputs = model(**inputs)
    boxes, scores = _detections(proc, outputs, ch_, fw + w)
    dets = []
    for b, s in zip(boxes, scores):
        cx = (b[0] + b[2]) / 2.0
        if cx < fw:
            continue
        dets.append((float(s), (float(b[0] - fw), float(b[1]), float(b[2] - fw), float(b[3]))))
    dets.sort(key=lambda t: -t[0])
    return dets[:keep_top]
