"""T2: YOLOE visual prompts. Each exemplar image is the reference, its tag box the visual prompt."""
from __future__ import annotations

import numpy as np

from src.teachers.common import keep_top

WEIGHTS = "runs/weights/yoloe-11l-seg.pt"  # Ultralytics asset, stored under runs/ (gitignored)


def run(items: list[dict], device: str, exemplars: dict[str, dict]) -> list[dict]:
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    model = YOLOE(WEIGHTS)
    rows: list[dict] = []
    for name, ex in exemplars.items():
        prompt = dict(bboxes=np.array([ex["box"]], dtype=np.float32), cls=np.array([0]))
        for it in items:
            res = model.predict(
                it["bgr"], refer_image=ex["bgr"], visual_prompts=prompt,
                predictor=YOLOEVPSegPredictor, conf=0.001, iou=0.5, max_det=10,
                device=device, verbose=False,
            )[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            dets = [
                {"crop_id": it["crop_id"], "variant": name, "score": float(s),
                 "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]), "y2": float(b[3])}
                for b, s in zip(boxes, scores)
            ]
            rows.extend(keep_top(dets, 10))
    return rows


# ---- P3 additions. run() above is unchanged, so P2 stays reproducible.

def make_prompted_yoloe(weights: str, ex: dict, device: str):
    """One YOLOE instance for ONE prompt. The first predict with refer_image computes the prompt
    embedding once (predictor.get_vpe) and stores it (model.set_classes). Later calls need no prompts."""
    import numpy as np
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    m = YOLOE(weights)
    m.predict(ex["bgr"], refer_image=ex["bgr"],
              visual_prompts={"bboxes": np.array([ex["box"]], dtype=np.float32), "cls": np.array([0])},
              predictor=YOLOEVPSegPredictor, conf=0.001, device=device, verbose=False)
    return m


def score_crop(model, crop_bgr: np.ndarray, device: str, conf: float = 0.001, iou: float = 0.5,
               max_det: int = 10) -> list[tuple[float, tuple[float, float, float, float]]]:
    """Top boxes for one crop with a prompted instance (no prompts passed here)."""
    res = model.predict(crop_bgr, conf=conf, iou=iou, max_det=max_det, device=device, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()
    return [(float(s), (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            for b, s in sorted(zip(boxes, scores), key=lambda t: -t[1])]
