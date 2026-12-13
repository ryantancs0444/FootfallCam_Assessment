# Phase 7 report: write-up, packaging, clean-up (Gate 7 closed, 13 Dec)

## Done
- `docs/WRITEUP.md` (about 2 pages), `README.md` (setup, one command, outputs), `docs/USER_GUIDE.md` (every script, Parts A–D).
- `run_demo.ps1 -Video PATH`: one-command run with the total time printed.
- `detect_staff.py`: `summary.json` records `peak_ram_mb`.
- `scripts/compare_runs.py`: frame-level agreement between two runs.
- Figures for the write-up: `docs/figures/p7_timeline_gpu.png`, `docs/figures/p7_trajectory_gpu.png`.
- Refactor (`docs/REFACTOR_PLAN.md`, Results): spike code archived, shared code moved into `src/`, ruff lint. Outputs byte-identical before and after.
- Several videos: `--video-name` on the labelling scripts and `build_dataset.py --split video` (`docs/USER_GUIDE.md` Part D, `DECISIONS.md` P7).

## After P7: shared-tag fix (frame 903)
- Cause: track 601's 15% padded crop reached track 616's tag, so both were credited with it and their yellow boxes overlapped. Same at frames 1202–1204 (833 and 830).
- Fix: `resolve_shared_tags` in `src/decision/assemble.py`, called by `detect_staff.py`; 4 tests in `tests/test_shared_tags.py`.
- Reran the gpu run, robustness and evaluate. Staff frames 139 → 137, two-staff frames 8 → 1, human-checked precision 0.947 → 0.961 (49 of 51). Robustness F1 moved by at most 0.01. The saved copies of the outputs (`runs/golden`) were updated.

## Checks
| check | result |
|---|---|
| tests | all pass |
| gpu run on the sample after every refactor change | `frames.csv`, `frame_summary.csv`, `segments.csv`, `person_rows.csv` byte-identical to the saved copies (until the shared-tag fix, which changed them on purpose) |
| chain dataset rebuilt with the new `build_dataset.py` | byte-identical (7021 files) |
| sample relabelled as a second video (`--video-name copy2`) | tracks, crops, PNG index, labels, label stats and anchor scores identical to the originals |
| two-video dataset (`--split video --videos sample copy2`) | foldA and foldB each 44 train / 44 val positives; `all` 88 train positives |

## Gate 7 status
**Closed (user decision, 13 Dec).** The submission is the gpu profile. Not done: the multi-video path has not been run on a real second video, and the threshold scripts' `--split video` path has only run on the sample plus a relabelled copy of it.
