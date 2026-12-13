# Phase 3: pseudo-labels and datasets (Gate 3 report)

Date: 10 Dec 2026. K1 written by the user (13/13 tests pass). Full test suite: 37 passed.
Checkpoints CP3 (15:30) and CP4 (19:30) were missed; nothing was cut.

## 1. Teachers on lossless crops
- 4576 person crops re-cut as PNG (JPEG vs PNG mean abs diff 0.69-1.17, limit 3: PASS).
- Smoke test against the P2 spike: worst diff YOLOE 0.0005, SAM 3 0.0005: PASS.
- Full run: YOLOE 0.052 s/crop, SAM 3 0.70 s/crop, finished 12:51 with exit 0. Outputs in runs/teachers/.
- **Lossless re-check on the 117 corrected spike negatives** (operating thresholds YOLOE 0.25, SAM 3 0.50):

  | crops | YOLOE FP | SAM 3 FP | both FP |
  |---|---|---|---|
  | JPEG (P2 spike) | 3 | 1 | 0 |
  | PNG (this run) | 2 | 0 | 0 |

  "Both" stays at 0, so no escalation. The two PNG firings: 601_936 (YOLOE 0.36; track 601 is now classed staff
  through a stitch) and 116_260 (YOLOE 0.30). runs/labels/lossless_recheck.json.

## 2. Stitches (step 7)
27 stitches at the user's "1% per frame gap" rule (fixed 1/2/3/5%: 0/5/12/29). 11 staff chains.
Several stitches are close to the tolerance (609→668: 118.9 px of 120; 601→678: 101 of 108).
**Chain audit** (docs/figures/p3_staff_chains_first_mid_last.jpg): chain 273 starts with tracks 273/295/394, a person
seated at a desk with their back to the camera (frames 380-866), then joins the walking hoodie wearer at 609. It may be
the staff member sitting down or a different person; the crops cannot tell. Impact is limited: crops of staff chains
without an accepted label are `staff_unlabelled` and are used as neither positives nor negatives, and the temporal
checks only look ±3 frames (±12 for propagation), which never crosses two tracks of a chain. The main effects are
fewer negative candidates and the old time-based split (section 5).

## 3. Labels (steps 6, 8, 9)
| tier | crops | visual check of every crop in the grid |
|---|---|---|
| gold | 36 | all on the tag (one doubtful: t833 f1196) |
| silver (kept) | 8 | all on the tag |
| propagated | 0 | no gap between golds had a matching low-score detection |
| gold_conflict | 2 | t753 f1064/f1066, both on the real tag |
| silver_rejected | 12 | most show a real tag (e.g. t324 f458 white shirt, t811, t635, t698) |
| staff_unlabelled | 508 | excluded |
| negative | 1796 | 73 tracks, teacher-silent, co-occurring with staff |
| unknown | 2214 | 88 tracks, excluded |

Track classes: 19 staff (11 chains, at most 3 staff tracks at once), 73 negative, 88 unknown.
**Rebuilt with max_rel_shift 0.15 (user decision, "Loosen and rebuild").** At 0.10, all 10 gold_conflict crops were on
the real tag (the person box changes shape when they bend or raise an arm). 0.15 and 0.20 give identical counts, so the
smaller change was kept: 8 golds recovered, 2 conflicts left, silver and silver_rejected unchanged.
The labels are clean but scarce: 44 positives, and only 1 in the white-shirt period (frame 506). Tracks 324, 635 and 811 show a clear tag but have only silver, so
they stay unknown. Possible further change (not applied): make a track staff when it has >= 2 silvers on its own. Grids: docs/figures/p3_tier_*.jpg.

## 4. Negatives and synthetic tags (steps 10, 11)
Training negatives = 3 × (real + synthetic positives), 30% hard (closest to firing), seed 0. One synthetic tag per
real training positive, pasted on negative crops of the training group only (docs/figures/p3_synthetic_chain_foldA.jpg).

## 5. Split (step 12): changed to the chain split (user decision)
The plan's rule (longest staff-free run between the anchors) gives a 2-frame run (559-560), split at frame 560; the
midpoint (683) is no better. 35 of 36 positives are at frame >= 816. Three splits were built and one YOLO26n trained per
fold (playbook settings, no blur: albumentations missing). runs/student/compare_splits.md:

| split | fold | val pos/neg | AP | P/R at the other fold's threshold |
|---|---|---|---|---|
| gap | A | 35/1077 | 0.39 | 1.00/0.03 (no usable threshold) |
| gap | B | 1/719 | 0.04 | 0.00/0.00 |
| midpoint | A | 35/812 | 0.39 | no predictions |
| midpoint | B | 1/984 | 0.11 | no predictions |
| chain | A | 18/898 | 0.97 | 0.77/0.94 at t=0.51 |
| chain | B | 18/898 | 0.71 | 1.00/0.17 at t=0.78 |

User chose **chain**: staff chains are split into two groups balanced on positives (18/18), negative tracks balanced on
crop count (898/898). Caveats: scores measure agreement with pseudo-labels; 18 val positives per fold; both groups are
mostly the hoodie outfit and share time windows, so this is not a cross-outfit or held-out-time test.

Datasets (data/dataset/chain/, gitignored):
| set | train pos / synth / neg | val pos / neg |
|---|---|---|
| foldA | 22 / 22 / 132 | 22 / 898 |
| foldB | 22 / 22 / 132 | 22 / 898 |
| all | 44 / 44 / 264 | 22 / 898 (monitoring only) |

(After the rebuild at max_rel_shift 0.15. The split table above was run on the 0.10 labels.)

Chain folds retrained on the 0.15 labels (runs/student/compare_splits_shift015.md):

| fold | val pos/neg | AP | own t: P/R (optimistic) | other fold's t: P/R (headline) |
|---|---|---|---|---|
| A | 22/898 | 0.95 | 0.33: 0.95/0.91 | 0.68: 1.00/0.05 |
| B | 22/898 | 0.86 | 0.68: 1.00/0.64 | 0.33: 0.39/0.91 |

Ranking quality improved for fold B (AP 0.71 -> 0.86) and held for fold A (0.97 -> 0.95). The thresholds do not
transfer between folds: t_A = 0.33 and t_B = 0.68, so each cross-applied headline is either very low recall or low
precision. With 22 val positives per fold the threshold is unstable; t_final = max(t_A, t_B) = 0.68 would be the
precision-first choice in P4. This is the main risk going into P4.

## 6. Gate 3 checklist
- K1 tests pass: yes (13/13, written by the user).
- Teacher run finished: yes. Lossless re-check: done, both-teacher FP = 0.
- Report and grids: this file, runs/labels/report.md, docs/figures/p3_*.jpg.
- Committed locally, not pushed.

## 7. Open points for the user
1. Silver-only tracks with clear tags stay unknown (section 3). max_rel_shift is now 0.15.
2. Chain 273's seated person (section 2).
3. min_predicted_positives = 20 in the plan is above the 18 val positives per fold; compare_splits.py used 5.
4. albumentations is not installed, so the playbook's blur augmentation is missing.
