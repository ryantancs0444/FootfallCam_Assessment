# User guide: running and using the staff-tag detector

Four parts. Most people need only **Part A**.

- **Part A: detect staff in a video.** Setup, run, read the outputs.
- **Part B: evaluate.** Audit sample, human check, evaluation tables, robustness, benchmark.
- **Part C: rebuild the models from scratch.** The full auto-labelling and training pipeline, in order.
- **Part D: train on several videos.** Label each video in its own folder and pool them.

All commands are PowerShell, run from the repo folder. Quote every path, because they may contain spaces.

```powershell
cd "D:\3. Learning AI\staff-tag-detection"
```

To keep the commands short, set the video path once per PowerShell window:

```powershell
$V = "D:\3. Learning AI\Specifications\sample.mp4"
```

---

## Part A: detect staff in a video

### A1. Install (once)

You need Windows, Python 3.11 (`py -3.11 -V` should print 3.11.x) and an NVIDIA GPU with CUDA 12.8 drivers.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The trained models are already in `models\`. Nothing needs training.

### A2. Run

```powershell
.\.venv\Scripts\python.exe scripts\detect_staff.py --video $V --profile gpu
```

Or with the wrapper script, which also prints the total time:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_demo.ps1 -Video $V
```

Options for `detect_staff.py` (`run_demo.ps1` takes `-Out`):

| option | default | meaning |
|---|---|---|
| `--profile gpu` | required | models and settings |
| `--device` | `0` | CUDA device |
| `--out DIR` | `outputs` | output root |
| `--t-low X` | from `config.yaml` | override the low threshold (for experiments) |

The sample (1341 frames) takes about 35 s on an RTX 5060, including model loading.

### A3. Read the outputs

Everything goes to `outputs\<video name>_<profile>\`:

| file | open it to… |
|---|---|
| `frame_summary.csv` | answer "which frames have staff?": one row per frame with `staff_present` (0/1) and `staff_count` |
| `frames.csv` | get positions: one row per staff member per frame with `track_id`, centre `x, y` (pixels), box `x1..y2`, `tag_score` |
| `segments.csv` | get time ranges: start/end frame and seconds of each staff run (`scope=any` for any staff, `scope=track` per person) |
| `annotated.mp4` | watch it: staff boxes highlighted, tag boxes drawn |
| `timeline.png` | see staff presence over time at a glance |
| `trajectory.png` | see where each staff member walked |
| `person_rows.csv` | debug: every person in every frame with tag score and decision |
| `summary.json` | settings, speed (`ms_per_frame`), `peak_ram_mb`, counts |

A frame with no staff still has one row in `frames.csv`, with `staff_present = 0` and empty position columns.

### A4. Compare two runs

Use this for before vs after a change (for example a new `t_low`):

```powershell
.\.venv\Scripts\python.exe scripts\compare_runs.py outputs\sample_gpu outputs_new\sample_gpu
```

It prints the staff-frame counts and the frame-level agreement.

### A5. Change the behaviour

The thresholds are in `config.yaml`, under `decision`:

| key | value | effect of raising it |
|---|---|---|
| `t_high` | 0.68 | fewer, surer staff frames |
| `t_low` | 0.272 | fewer faint-tag frames accepted next to clear ones |
| `link_window` | 5 | how far (in frames) a faint score may be from a clear one; raising it accepts more faint frames |
| `max_gap` | 3 | longest gap (in frames) filled between visible frames; raising it fills more |

Re-run A2 after editing. The values were chosen on validation data (see `DECISIONS.md`), so record any change there.

### A6. Run the tests and the linter

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

The linter is a development tool. Install it once with `.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`, then:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
```

---

## Part B: evaluate

Needs a finished run on the video (A2). Outputs go to `outputs\eval\`.

1. **Make the audit sample:** 135 person crops in 5 grids, plus `audit_template.csv`.

   ```powershell
   .\.venv\Scripts\python.exe -m src.eval.audit --run outputs\sample_gpu --video $V
   ```

2. **Human check** (about 10 minutes). One crop at a time; the AI verdict is hidden.
   - Keys: `y` visible, `n` not visible, `u` unsure, `b` back, `q` quit.
   - It saves as you go and resumes where you stopped.

   ```powershell
   .\.venv\Scripts\python.exe scripts\human_check.py --video $V
   ```

3. **Robustness:** this takes a few minutes: 7 transforms. It makes rotated, mirrored, brightened, blurred and downscaled copies and runs the detector on each.

   ```powershell
   .\.venv\Scripts\python.exe scripts\robustness.py --video $V
   ```

4. **Evaluation tables:** writes `evaluation.md`, `headline.md` and the failure gallery. It uses the robustness results from step 3.

   ```powershell
   .\.venv\Scripts\python.exe scripts\evaluate.py --video $V
   ```

5. **Speed benchmark:** writes `runs\benchmark.json`.

   ```powershell
   .\.venv\Scripts\python.exe scripts\benchmark.py --video $V
   ```

Start with `outputs\eval\headline.md`, then `evaluation.md` sections A–H.

---

## Part C: rebuild the models from scratch

Only needed to retrain on a new video. Needs the gpu install, the task PDF, and SAM 3 access. For SAM 3, accept Meta's licence on Hugging Face and run `hf auth login` yourself. Steps 1–10 take a few hours in total, mostly steps 5 and 8. Each step writes to `data\` or `runs\`, which git ignores.

| # | step | command (after `.\.venv\Scripts\python.exe`) |
|---|---|---|
| 0 | check SAM 3 access | `scripts\check_sam3_access.py` |
| 1 | video facts and contact sheet | `scripts\video_info.py --video $V` |
| 2 | exemplars from the PDF | `scripts\extract_exemplars.py --pdf "D:\3. Learning AI\Specifications\AI Evaluation Test.pdf"` |
| 3 | track every person | `-m src.tracking --video $V --weights runs\weights\yolo26s.pt --out-csv data\tracks.csv` |
| 4 | person crops (every 2nd frame) | `-m src.crops --video $V --tracks data\tracks.csv --out data\crops` |
| 5 | find the anchor frames | `scripts\find_anchors.py --video $V` |
| 6 | *(not needed)* the P2 teacher comparison | skipped: its code is not in the repo, and its results are summarised in `docs/WRITEUP.md` section 3 |
| 7 | lossless PNG crops for the teachers | `scripts\export_png_crops.py --video $V` |
| 8 | run the two teachers (long; resumable) | `scripts\run_teachers.py` (add `--resume` after a stop) |
| 9 | K1 labels, stitching, propagation | `scripts\build_labels.py --video $V`, then `scripts\label_grids.py` to check visually |
| 10 | build the datasets (chain split) | `scripts\build_dataset.py --split chain` |
| 11 | train fold students | `scripts\train_student.py --data data\dataset\chain\foldA\data.yaml --name chain_foldA` and the same for `foldB` |
| 12 | compare folds | `scripts\compare_splits.py --methods chain` |
| 13 | self-training round | `scripts\self_train.py build`; train `chain_foldA_st` and `chain_foldB_st` on `data\dataset\chain_st\<fold>\data.yaml`; then `scripts\self_train.py evaluate` |
| 14 | choose `t_high` (writes `config.yaml`) | `scripts\choose_thresholds.py --suffix-a _st` (drop `--suffix-a` if self-training was not kept) |
| 15 | train the final model | `scripts\train_student.py --data data\dataset\chain\all\data.yaml --name chain_all --epochs 36 --patience 36` |
| 16 | copy the final models into `models\` | `scripts\export_models.py` |
| 17 | choose `t_low` (writes `config.yaml`) | `scripts\choose_hysteresis.py` |
| 18 | run and evaluate | Part A, then Part B |

Notes:
- Step 3 needs `runs\weights\yolo26s.pt` and step 11 needs `runs\weights\yolo26n.pt`. These are Ultralytics weights: if they are missing, download them with `.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo26s.pt')"` (and `yolo26n.pt`), then move the files into `runs\weights\`.
- Step 15 uses 36 epochs, the median best epoch of the fold models. Re-check it from the fold logs.
- Every threshold the scripts choose is written to `runs\` and `config.yaml`. Record each one in `DECISIONS.md`.

---

## Part D: train on several videos

Use this to add a second video (same tag, same criteria) and train one model on all of them. Every labelling script in Part C steps 3–9 takes `--video-name NAME`, which keeps that video's data in its own folders:

| what | sample (no `--video-name`) | another video |
|---|---|---|
| tracks, crops, anchors, labels | `data\` | `data\videos\NAME\` |
| teacher outputs | `runs\teachers\` | `runs\teachers\NAME\` |
| label stats and grids | `runs\labels\` | `runs\labels\NAME\` |

Names may use letters, digits, `_` and `-`. The PDF exemplars (`data\exemplars\`) are shared.

1. **Label the new video.** Run Part C steps 3, 4, 7, 8 and 9 with `$V` set to the new video and `--video-name NAME` added to each command. Step 8 (teachers) is the slow one: roughly 1–1.5 s per crop, resumable with `--resume`. Step 5 (anchors) is optional: the video split does not use anchors.

   ```powershell
   $N = "cam2"
   .\.venv\Scripts\python.exe -m src.tracking --video $V --weights runs\weights\yolo26s.pt --video-name $N
   .\.venv\Scripts\python.exe -m src.crops --video $V --video-name $N
   .\.venv\Scripts\python.exe scripts\export_png_crops.py --video $V --video-name $N
   .\.venv\Scripts\python.exe scripts\run_teachers.py --video-name $N
   .\.venv\Scripts\python.exe scripts\build_labels.py --video $V --video-name $N
   .\.venv\Scripts\python.exe scripts\label_grids.py --video-name $N
   ```

   Look at the grids in `runs\labels\cam2\grids\` before going on: if the gold tier shows things that are not tags, stop there.

2. **Build the pooled dataset.** `sample` means the original `data\` layout. Each fold validates on one whole video and trains on the others (`foldA` holds out the first video, `foldB` the second, …); `all` trains on every video.

   ```powershell
   .\.venv\Scripts\python.exe scripts\build_dataset.py --split video --videos sample cam2
   ```

   It writes `data\dataset\video\` and `runs\dataset\video\split.json` and `counts.json`.

3. **Train.** The fold and final models train exactly as in Part C steps 11 and 15, pointing at the new dataset:

   ```powershell
   .\.venv\Scripts\python.exe scripts\train_student.py --data data\dataset\video\foldA\data.yaml --name video_foldA
   ```

   The fold scores answer the key question directly: how well does a model trained on one video do on another?

**Threshold scripts for video folds:** `choose_thresholds.py`, `choose_hysteresis.py` and `self_train.py` take `--split video` (also `compare_splits.py --methods video`). They write `runs/thresholds_video.json`, `hysteresis_video.*` and `self_training*_video.json`, so the chain results stay. Train the fold models as `video_foldA`, `video_foldB`, … first. With more than two folds, each fold is scored at the largest threshold chosen on the others. `config.yaml` is only changed without `--no-write-config`. This part has been checked by relabelling the sample under a second name (identical labels) and building a two-video dataset, not on a real second video.

---

## Troubleshooting

| symptom | fix |
|---|---|
| `error: the following arguments are required: --video` | add `--video $V` (or the full quoted path) |
| `.venv not found` | run the install in A1 first |
| `running scripts is disabled on this system` | start the `.ps1` with `powershell -ExecutionPolicy Bypass -File ...` |
| `--video-name: use letters, digits, _ and - only` | pick a name without spaces or slashes |
| `'sample' is ambiguous` | a folder `data\videos\sample` exists; rename it |
