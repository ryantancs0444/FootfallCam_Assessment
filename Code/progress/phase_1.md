# Phase P1: people, crops and anchor frames (9 Dec 2026)

**Status:** P1 steps done. Stopped at Gate 1 for orchestrator review. Nothing pushed.

## Done

| Step | Result |
|---|---|
| YOLO26s weights | `runs/weights/yolo26s.pt` (19.5 MB, Ultralytics assets v8.4.0). Loads as `detect`, class 0 = person. **No YOLO11s fallback needed.** |
| 1. Tracking (`src/tracking.py`) | 1341 frames, 9162 person rows, **180 tracks**. 57.3 s on the RTX 5060 (23.4 fps). |
| 1. Debug video | `runs/tracking/tracks_debug.mp4`: 1341 frames, 25 fps, 960×720, boxes and IDs drawn |
| 2. Crops (`src/crops.py`) | **4576 crops** from every 2nd frame, 170 tracks, `data/crops/<track>/<frame>.jpg`, long side 320 |
| 2. Crop transform | `data/crops/crops_index.csv` maps each crop back to the frame. Spot check of 5 random crops: recomputed crop matches the saved file (mean abs diff 0.71 to 0.88, JPEG noise). |
| 3. Anchors (`scripts/find_anchors.py`) | Both exemplars found, both above 0.6. Details below. |
| 4. Report | This file. Anchor images in `docs/figures/`. |

## Track statistics

- Tracks: **180**
- Length in frames: min 1, p25 4, **median 15**, p75 42, max 829
- Tracks shorter than 10 frames: **77** (43%). The crowd and frequent occlusion fragment IDs. This is expected for ByteTrack on this scene, and it is why the nearby-fragment check exists.
- Full per-track table: `runs/tracking/tracking_summary.json`

## Anchor frames

Frame numbers are 0-based decoding indices. The spec's approximate periods (white shirt about 385 and 470, hoodie about 935) are sanity checks only. They are not used in `src/`.

| Exemplar | Score | Frame | Rotation | Scale | Rect (x1,y1,x2,y2) | Anchor track | Track IoU | Passes 0.6 |
|---|---|---|---|---|---|---|---|---|
| `pdf_img_1` (black hoodie, overhead) | **0.9991** | **860** | 0° | 1.00 | 470, 72, 627, 277 | **564** (31 frames, 831 to 861) | 0.68 | yes |
| `pdf_img_2` (white shirt, overhead) | **0.9985** | **506** | 0° | 1.00 | 455, 537, 585, 720 | **352** (3 frames, 505 to 507) | 0.68 | yes |

Both anchors fall near the spec's periods (860 is near the hoodie period, 506 near the white-shirt period). The orchestrator should confirm this.

### Why the scores are so high

The exemplars are exact crops of `sample.mp4`, so a near-1.0 score at scale 1.0 is expected. It shows that the mapping works. It says nothing about how well the template generalises.

### Other peaks (not forced)

- `pdf_img_1`: the best match outside ±50 frames of the anchor is **frame 1118, score 0.856**. Possibly the same person later, possibly someone else in dark clothing. Not resolved.
- `pdf_img_2`: the best match outside ±50 frames is **frame 429, score 0.757**. This falls in the spec's white-shirt period, so it is probably the same person. Not resolved.

### Rotation 180

Searched as an addition to the playbook, because the spec calls `pdf_img_2` upside down. Best 180° scores: `pdf_img_1` 0.708 (frame 890), `pdf_img_2` 0.552 (frame 350). The upright match is clearly better, so the video is upright relative to the exemplars.

## Known negatives (±50 frames around each anchor)

| Anchor | Tracks in window | Clean negatives | Suspect (excluded) |
|---|---|---|---|
| hoodie, track 564 | 22 | **20** | 38, 394 |
| white shirt, track 352 | 22 | **19** | 248, 347, 359 |

A track is suspect if (a) its box overlaps the anchor track with IoU > 0.3 in a shared frame, or (b) within ±10 frames of the anchor its box centre is within one anchor-box height of the anchor. Rule (a) found nothing because the white-shirt anchor track lasts only 3 frames. Rule (b) was added for that reason. Full detail, including the distance ratio for each track: `data/anchors/anchors.json`.

## Artifacts

| Path | Git | Contents |
|---|---|---|
| `runs/weights/yolo26s.pt` | ignored | detector weights |
| `data/tracks.csv` | ignored | 9162 rows: frame, track_id, x1, y1, x2, y2, conf |
| `runs/tracking/tracks_debug.mp4` | ignored (`*.mp4`) | debug video |
| `runs/tracking/tracking_summary.json` | ignored | settings, runtime, per-track table |
| `data/crops/` | ignored | 4576 crops, `crops_index.csv`, `crops_summary.json` |
| `data/anchors/match_scores.csv` | ignored | best score per frame, exemplar and rotation (5364 rows) |
| `data/anchors/anchors.json` | ignored | anchors, anchor tracks, negatives, settings |
| `docs/figures/p1_anchor_pdf_img_1_frame860.jpg` | committed | hoodie anchor frame (green = match, yellow = anchor track) |
| `docs/figures/p1_anchor_pdf_img_1_match_x3.jpg` | committed | hoodie matched region, 3× |
| `docs/figures/p1_anchor_pdf_img_2_frame506.jpg` | committed | white-shirt anchor frame |
| `docs/figures/p1_anchor_pdf_img_2_match_x3.jpg` | committed | white-shirt matched region, 3× |

## Commands

```powershell
.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('runs/weights/yolo26s.pt')"
.\.venv\Scripts\python.exe -m src.tracking --video "D:\3. Learning AI\Specifications\sample.mp4" --weights runs/weights/yolo26s.pt --out-csv data/tracks.csv --out-video runs/tracking/tracks_debug.mp4 --summary runs/tracking
.\.venv\Scripts\python.exe -m src.crops --video "D:\3. Learning AI\Specifications\sample.mp4" --tracks data/tracks.csv --out data/crops
.\.venv\Scripts\python.exe scripts\find_anchors.py --video "D:\3. Learning AI\Specifications\sample.mp4"
```

## Problems

1. **`lap` auto-installed.** Ultralytics installed `lap==0.5.14` into `.venv` during the tracking run, which ByteTrack needs. It is now pinned in `requirements.txt`.
2. **Negative check revised.** The first anchor run used only the IoU check, which found no suspects. The white-shirt anchor track is 3 frames long, so that check was too weak. I added the nearby-fragment check (rule b) and re-ran `find_anchors.py`. Only the negatives changed; the anchor frames and scores were identical.
3. **Fragmented anchor track.** The white-shirt anchor track (352) lasts only 3 frames. The person is probably split across other IDs. Negatives for that anchor are therefore weaker.
4. **Two unresolved peaks** (above). The hoodie template also scores 0.856 at frame 1118.

## Gate 1 checklist

- [x] Two anchors with score ≥ 0.6 (0.9991 and 0.9985)
- [x] Anchor images saved (`docs/figures/`)
- [ ] **Orchestrator check:** anchors fall in the white-shirt and hoodie periods (both are near them). The 1118 peak and the 3-frame track still need a look.

## Questions for the orchestrator

1. Is the hoodie peak at frame 1118 (0.856) the same person? If yes, it is a second positive region for later training.
2. Accept the white-shirt anchor on track 352 (3 frames), or should the person be re-linked across IDs before the negatives are used?
3. Accept the 180° rotation search as a documented addition?
