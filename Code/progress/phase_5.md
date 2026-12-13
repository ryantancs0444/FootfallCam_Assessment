# Phase 5 report: runtime pipeline (Gate 5)

## Done
- **K2 (`src/decision/hysteresis.py`):** All 13 K2 tests pass.
- **Multi-staff assembly (`src/decision/assemble.py`):** per-track K2, one row per staff per frame, `frame_summary.csv`, `segments.csv`. Tests in `tests/test_runtime_multistaff.py` (3 pass). Full suite: 53 passed.
- **t_low (`scripts/choose_hysteresis.py`):** fraction 0.4 on both folds (lowest on the grid that keeps crop precision >= 0.95). Final t_low = 0.4 x 0.68 = **0.272**, written to `config.yaml`.
- **`scripts/detect_staff.py --profile gpu`:** outputs in `outputs/<video>_<profile>/`.

## Sample run (`Specifications/sample.mp4`, 1341 frames, 25 fps)

| profile | ms/frame | staff present frames | staff_count max | frames with 2+ staff |
|---|---|---|---|---|
| gpu | 25.1 | 139 | 2 | 8 |

- gpu timing includes tracking, tag scoring and K2, excluding the annotated video writing.

## Rule check
- `grep` over `src/` and `scripts/detect_staff.py` for frames 506, 860, 1118, 429, "hoodie", "shirt", "outfit": no matches.

## Open points (not fixed)
- **Fold threshold instability (carried over):** fold B at fold A's threshold 0.30 gives precision 0.20 with K2 (0.33 without K2). Fold A at 0.68 gives precision 1.00, recall 0.50. The final t_high = 0.68 is the conservative choice. Expect low recall on the sample.
- **Annotated video:** one frame of the gpu run checked by eye (frame 903). Some staff boxes show no yellow tag box in that frame, even though the track's score is above t_high. Not diagnosed. The full video has not been watched.
- Runtime stitching: none (decided in the plan, for precision).

## Files
- `src/decision/hysteresis.py`, `src/decision/assemble.py`
- `scripts/detect_staff.py`, `scripts/choose_hysteresis.py`
- `tests/test_runtime_multistaff.py`
- `config.yaml` (decision.t_low = 0.272)
- `runs/hysteresis.json`, `runs/hysteresis.md` (not committed: runs/ is ignored)
