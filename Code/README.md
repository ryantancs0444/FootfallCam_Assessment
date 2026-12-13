# Staff name-tag detection

Finds the frames of an overhead fisheye video in which a staff member is present, and gives the (x, y) centre of each staff member's box. **A person counts as staff in a frame only if their name tag is visible in that frame.** No frame was labelled by hand: labels come from two teacher models, the PDF exemplars, synthetic tags and temporal rules (see [docs/WRITEUP.md](docs/WRITEUP.md)).

| stage | model | speed on an RTX 5060 |
|---|---|---|
| person detection + tracking | YOLO26s @960 + ByteTrack, every frame | 9.5 ms/frame |
| tag detection | YOLO26n @320 on each padded person crop | 9.9 ms/frame |
| decision | per-track hysteresis (K2) | negligible |
| **end to end** | | **24 ms/frame (≈ 41 fps)** |

Trained weights are in `models/` (committed), so no training is needed to run it.

## Setup

Windows, Python 3.11, an NVIDIA GPU with CUDA 12.8 drivers.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

Quote the path: it may contain spaces.

```powershell
.\.venv\Scripts\python.exe scripts\detect_staff.py --video "PATH\TO\video.mp4" --profile gpu
```

Or with the wrapper, which also prints the total time:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Video "PATH\TO\video.mp4" -Profile gpu
```

## Outputs

Written to `outputs/<video name>_gpu/`:

| file | contents |
|---|---|
| `frame_summary.csv` | one row per frame: `staff_present` (0/1), `staff_count` |
| `frames.csv` | one row per staff member per frame: track id, centre `x, y`, box, tag score. A frame with no staff has one row with `staff_present = 0` |
| `segments.csv` | runs of consecutive staff frames, for any staff (`scope = any`) and per track |
| `person_rows.csv` | every tracked person per frame, with tag score and the visible decision |
| `annotated.mp4` | the video with person boxes (staff highlighted) and tag boxes |
| `timeline.png`, `trajectory.png` | staff presence over time; staff centre paths |
| `summary.json` | settings, timing, counts |

## Results on the sample (details in [docs/WRITEUP.md](docs/WRITEUP.md))

- Human-checked crops (stratified, 127 decided): **precision 0.961** (95% CI 0.868–0.989). Recall is not estimated from that sample; among randomly drawn predicted-negative crops, 1 of 44 had a visible tag.
- 137 of 1341 frames with staff, up to 2 staff at once.

## Training on more videos

The labelling scripts take `--video-name NAME` and keep each video's data in `data/videos/NAME/`. `scripts/build_dataset.py --split video --videos sample NAME` pools the videos into one dataset, with folds that each validate on a whole unseen video. See [docs/USER_GUIDE.md](docs/USER_GUIDE.md), Part D.

## Repository

| path | what |
|---|---|
| `scripts/detect_staff.py` | runtime |
| `src/decision/` | K2 hysteresis and per-track assembly |
| `src/autolabel/`, `src/teachers/` | teachers and K1 consensus (training only) |
| `src/datapaths.py` | per-video data folders |
| `src/eval/`, `scripts/evaluate.py`, `scripts/robustness.py` | metrics, audit, evaluation |
| `config.yaml` | thresholds (`decision`) and settings |
| `DECISIONS.md` | every threshold and assumption with its reason |
| `progress/` | phase reports P0–P7 |
| `tests/` | `.\.venv\Scripts\python.exe -m pytest tests -q` |
| `ruff.toml`, `requirements-dev.txt` | lint: `.\.venv\Scripts\python.exe -m ruff check .` |
| `docs/USER_GUIDE.md` | step-by-step guide to every script |
