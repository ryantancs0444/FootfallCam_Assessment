# Refactoring plan (before the push)

**Goal:** remove code that is no longer used and repeated boilerplate, so the repo reads cleanly on GitHub.
**Rule:** no change in behaviour. The detector's outputs, the thresholds and the models stay exactly as they are.

Status: **done, 13 Dec**, on branch `refactor/cleanup`, merged into `main` locally. Decisions: spike code archived (A1), ruff added (B). See **Results** at the end.

## What the scan found (13 Dec)

The code is 5,616 lines in 26 scripts, 20 `src` modules and 10 test files. I checked it with an AST scan: unused imports, functions nobody calls, duplicated helpers and import graphs.

| finding | where | lines |
|---|---|---|
| Unused imports | `compare_splits.py` (`cv2`), `run_teachers.py` (`np`), `spike_report.py` (`defaultdict`), `src/teachers/template.py` (`tag_crop`) | 4 |
| Spike-only teachers, dropped in P2 and loaded only by `run_spike.py` | `src/teachers/owlv2.py`, `dino_retrieval.py`, `template.py` | 171 |
| Spike-only scripts | `run_spike.py`, `spike_report.py` | 362 |
| Library code living in scripts and imported by other scripts | `compare_splits.py` → used by `choose_thresholds.py` and `self_train.py`; `choose_hysteresis.py` → used by `evaluate.py` | about 150 to move |
| Repeated boilerplate | `REPO = ...` and `sys.path.insert` in 12 scripts (23 `# noqa: E402`); config loading in 6 scripts; `ROOT` vs `REPO` naming in 3 scripts | about 40 |
| Duplicated small helpers | `fmt` (in `compare_splits.py` and `evaluate.py`); `iou` (in `find_anchors.py` and `autolabel/consensus.py`); crop padding `PAD = 0.15` in 4 files | about 25 |
| Two crop-padding functions with **different rounding** | `detect_staff.crop_box` (floor) vs `src/crops.padded_region` (round) | keep both (see step 5) |

No functions are defined and never called, and there is no commented-out code or TODO/FIXME left. Most of the gain is in the spike code and the boilerplate. Expected net reduction: about 550–600 lines, roughly 10%.

## Safety net (set up before any change)

1. Work on a branch: `refactor/cleanup`. Make one commit per step below, so any step can be reverted alone.
2. Save **golden outputs** from the current code into `runs/golden/`:
   - `frames.csv`, `frame_summary.csv` and `segments.csv` from a gpu run on the sample;
   - `outputs/eval/evaluation.json`.
3. After **every** step, check all of these:
   - `pytest tests -q`: 63 pass;
   - `python -m py_compile` on every `.py` file;
   - gpu re-runs: the three CSVs are **byte-identical** to golden (`git diff --no-index --stat`);
   - after steps 3–5: `evaluate.py` gives identical numbers in `evaluation.json`;
   - `--help` works for every script with arguments.

   If any output differs, revert that step. Do not adjust the code to match.

## Steps

| # | step | risk | check |
|---|---|---|---|
| 1 | Remove the 4 unused imports | none | tests, compile |
| 2 | Spike code (your decision A): move or delete `run_spike.py`, `spike_report.py` and the OWLv2, DINOv2 and template teachers. Keep `src/teachers/common.py`, `sam3.py`, `yoloe_vp.py` and `check_sam3_access.py` (all used by `run_teachers.py`). Update USER_GUIDE step C6 and the WRITEUP references. | low: nothing in the kept pipeline imports them (checked) | grep for the names; tests |
| 3 | Move shared functions from scripts into `src`: `score_fold`, `at`, `ap`, `best_map50`, `read_label` → `src/eval/fold_scoring.py`; `score_val` → `src/eval/`. The scripts then import from `src`. `compare_splits.py` keeps only its CLI. | low | `choose_thresholds.py --no-write-config` and `choose_hysteresis.py --no-write-config` give identical JSON |
| 4 | Add one `src/paths.py`: `REPO`, `load_config()`, and the `sys.path` setup in one place. Rename `ROOT` → `REPO`. Each script then has 2 boilerplate lines instead of 4–6. | low | every script's `--help`; golden outputs |
| 5 | Merge duplicated helpers: one `fmt`; `find_anchors.py` uses `consensus.iou`; `PAD` read from one constant. **Do not merge** `crop_box` and `padded_region`: they round differently, and merging would shift crops by 1 px and change the scores. Document the difference in a comment instead. | low | golden outputs, evaluation.json |
| 6 | Optional lint (your decision B): add `ruff` (from PyPI) as a dev tool with rules F401/F841/F811 only (unused imports and variables, redefinitions), run it, and fix what it reports. No auto-formatting: that would rewrite every file and bury the real changes. | none | ruff clean, tests |
| 7 | Update `README.md`, `docs/USER_GUIDE.md` and `progress/phase_7.md`; merge the branch into `main` locally | none | guide commands still run |

Estimated time: about 1–1.5 hours including the golden-output re-runs. No retraining is needed.

## Out of scope (unchanged)

- The K1, K2 and K3 bodies (`consensus.py`, `hysteresis.py`, `metrics.py`): only their imports may change, if step 4 needs it.
- `detect_staff.py` logic, thresholds, `config.yaml` values, models, and the test assertions.
- Docstrings that name the phase and step ("P3 step 6"): they link the code to the progress reports.
- Debug flags such as `--limit` and `--resume`: they are useful for re-running the long teacher jobs.

## Decisions for you

- **A. Spike code:**
  - (1) **move** it to `archive/p2_spike/`, with a one-line README saying it reproduces the P2 teacher comparison and is not part of the pipeline; or
  - (2) **delete** it, since git history keeps it.

  Recommendation: (1) move it. The write-up quotes the spike results, so a reviewer can still find the code that produced them.
- **B. Lint tool:** add `ruff` (lint only) as a dev dependency, or skip it. Recommendation: add it. It is one small package and stops unused imports from coming back.

## Results (13 Dec)

Every step passed the safety net: 63 tests pass, all files compile, every script's `--help` works, and the gpu outputs are byte-identical to the golden copies. Steps 3–5 also gave a byte-identical `evaluation.json`.

| step | done | notes |
|---|---|---|
| 1 | yes | 2 unused imports removed in pipeline code (the other 2 were in spike files, cleaned while archiving) |
| 2 | yes | moved to `archive/p2_spike/` (532 lines) with a README; later (13 Dec) removed from the repo and kept only in a local archive, and the `--smoke` check that needed it was removed from `run_teachers.py` |
| 3 | yes | `src/eval/fold_scoring.py`; re-running `choose_thresholds`, `choose_hysteresis` and `compare_splits` gave identical JSON, and `config.yaml` is unchanged |
| 4 | **partly** | `ROOT` renamed to `REPO`. A `src/paths.py` was **not** added: a script must put the repo on `sys.path` before it can import anything from `src`, so the helper would save no lines |
| 5 | yes, except `fmt` | one `runtime_crop_box` (floor rounding) replaces 3 copies; `find_anchors.py` uses the K1 `consensus.iou` (anchors re-run identical). The two `fmt` functions print differently (`n/a` vs `-`), so merging them would change the reports; they stay |
| 6 | yes | `ruff.toml` (rule set F), `requirements-dev.txt`; it found 1 unused variable (`run_teachers.py`), now removed |

Size: pipeline code (`scripts/` + `src/`) went from 5,167 to about 4,630 lines. Almost all of the reduction is the archived spike code; the other steps were about structure, not length.

Found while checking, not changed: `find_anchors.py` fails if `--fig-dir` is relative or outside the repo (it stores figure paths relative to the repo root). The defaults work.
