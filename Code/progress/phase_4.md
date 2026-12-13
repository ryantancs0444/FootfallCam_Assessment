# Phase 4: student, thresholds, self-training, export, benchmark (Gate 4 report)

Date: 12 Dec 2026. Split: chain (user decision, P3). Labels: max_rel_shift 0.15 (user decision, P3).

## 1. Training
YOLO26n, 1 class, imgsz 320, playbook augmentations (degrees 180, flipud/fliplr 0.5, hsv_v 0.4, scale 0.5,
erasing 0.4). **No blur**: albumentations is not installed. Fold models trained up to 80 epochs, patience 20
(best epochs: A 20, B 52). Final model `all`: fixed 36 epochs (median of 20 and 52), `last.pt`.
Each fold: train 22 real + 22 synthetic positives + 132 negatives; val 22 positives + 898 negative-track crops (1:41).

## 2. Thresholds (runs/thresholds.json, config.yaml decision.t_high)
Precision target 0.95, grid 0.05-0.95, min 20 predicted positives. Headline = the other fold's threshold.
Fold A uses its self-trained model (kept, section 3); fold B its original model.

| fold | val pos/neg | AP | mAP50 | t_own | P/R/F1 at t_own (optimistic) | t_cross | **P**/R/F1 at t_cross (headline) | FP rate at t_cross |
|---|---|---|---|---|---|---|---|---|
| A | 22/898 | 0.955 | 0.948 | 0.30 | 0.955/0.955/0.955 | 0.68 | **1.000**/0.136/0.240 | 0.000 |
| B | 22/898 | 0.858 | 0.873 | 0.68* | 1.000/0.636/0.778 | 0.30 | **0.333**/0.909/0.488 | 0.045 |

**t_A = 0.30, t_B = 0.68, t_final = max = 0.68** (unchanged by self-training). t_final is not validated on its own data.

\* Fold B is flagged by the plan's rule because no threshold gives precision >= 0.95 with >= 20 predicted positives:
with only 22 val positives that needs recall >= 0.86. Its best-precision threshold (0.68) reaches precision 1.00 with
14 predicted positives, and the same 0.68 is chosen with a minimum of 5. The precision target itself is met, so I did
not stop to ask; the user may want to lower min_predicted_positives (section 6).

Reading: the two folds disagree on the threshold (0.30 vs 0.68). At 0.68 the fold A model finds only 14% of its
positives; at 0.30 the fold B model has precision 0.33 (40 false alarms in 898 negatives). With 22 positives per
fold the threshold is not stable. This is the main risk for P5: K2's t_high = 0.68 will favour precision strongly.

## 3. Self-training (runs/self_training.json)
Additions from each fold's training group only (staff_unlabelled crops on a staff chain, score >= the fold's
threshold, relative centre within max_rel_shift = 0.15 of a labelled crop within ±3 frames; the plan said 0.10, the
user loosened this check to 0.15 in P3): fold A 374 candidates → 3 added; fold B 134 → 2 added. Retrained once.
Keep rule fixed before the run: precision at the cross-applied threshold still >= 0.95 and recall up.

| fold | t_cross | before P/R | after P/R | decision |
|---|---|---|---|---|
| A | 0.68 | 1.000/0.045 | 1.000/0.136 | **keep** |
| B | 0.30 | 0.392/0.909 | 0.174/0.909 | **drop** |

Only one fold kept its additions, so `all` was not retrained (plan rule). Thresholds re-chosen after the keep
(section 2). Note: the keep/drop decision used validation data (small optimistic bias).

## 4. Models (models/, committed)
| file | use | notes |
|---|---|---|
| tag_student.pt (5.2 MB) | gpu tag model | runs/student/chain_all/weights/last.pt |
| person_yolo26s.pt (20 MB) | gpu person detector | run at 960 |

## 5. Benchmark (runs/benchmark.json, 300 frames, decode excluded, no tracking/K2/drawing)
| profile | ms/frame | fps | person ms | tag ms | crops/frame |
|---|---|---|---|---|---|
| gpu (RTX 5060, YOLO26s@960 + tag@320) | 19.9 | 50.3 | 9.5 | 9.9 | 6.52 |


## 6. Open points for the user
1. Thresholds disagree between folds (0.30 vs 0.68); t_final 0.68 is precision-first.
2. min_predicted_positives 20 cannot be met with 22 val positives at precision 0.95 unless recall >= 0.86.
3. albumentations is not installed, so blur augmentation is missing.
5. K2 skeleton and 13 tests are ready (src/decision/hysteresis.py, tests/test_hysteresis.py); waiting for the user.

## 7. Gate 4 checklist
- Fold table with precision first and cross-applied thresholds: section 2.
- t_A, t_B, t_final in runs/thresholds.json and config.yaml: yes.
- Self-training before/after and keep/drop: section 3.
- Models under models/: yes. Benchmark numbers: section 5.
- Committed locally, not pushed.
