# Phase 6 report: evaluation (Gate 6)

Headline: precision first. Recall next to it. Tables: `outputs/eval/evaluation.md`; headline: `outputs/eval/headline.md`. Outputs are not committed (gitignored).

## Status
- K3 `src/eval/metrics.py`: 10 tests pass.
- Audit sample: 135 crops in 5 grids (`outputs/eval/audit/`). AI-audited verdicts are an AI model's visual reads and are superseded by the human check.
- **Human check done by the user:** 135 of 135 verdicts (56 visible, 71 not visible, 8 unsure). AI vs human agreement 0.704, so the AI-audited numbers are not used as the headline.

## Results (sample, gpu unless stated)
- **Held-out pseudo-labels, cross-applied thresholds** (not ground truth):
  - fold A at t = 0.68, t_low = 0.272: precision 1.00, recall 0.50, F1 0.67.
  - fold B at t = 0.30, t_low = 0.12: precision 0.20, recall 0.91. The threshold instability is still open.
- **Ablation on held-out crops:**
  - fold A: single threshold recall 0.14, hysteresis 0.50, gap fill adds nothing (same numbers). The gap fill is not contributing on crops sampled every 2nd frame.
  - fold B: single threshold precision 0.33, hysteresis 0.22, full 0.20. Hysteresis adds false positives on fold B.
- **Human-checked (headline; stratified, n = 127 decided, 8 unsure left out):** precision 0.947 (95% CI 0.856–0.982); tp 54, fp 3, fn 2, tn 68. Recall and F1 are not estimated because the sample over-weights predicted positives and borderline crops.
- **Misses among predicted negatives:** 1 of 44 decided crops in the predicted-negative stratum (randomly drawn within the stratum) had a visible tag, about 2%.
- **AI-audited (superseded):** precision 0.83 (95% CI 0.70–0.91), n = 102, 33 unsure left out.
- **Structural:** anchor frame 860 is flagged as staff; anchor frame 506 is not. Multi-staff frames: 8 (reported, not counted).
- **xy jitter:** per-track median step 5–17 px (see `evaluation.md` section E).

## Robustness (vs the original run of the same profile)
| profile | transform | precision | recall | F1 |
|---|---|---|---|---|
| gpu | rot90 | 0.857 | 0.302 | 0.447 |
| gpu | rot180 | 0.865 | 0.784 | 0.823 |
| gpu | mirror | 0.925 | 0.892 | 0.908 |
| gpu | bright_up | 0.929 | 0.935 | 0.932 |
| gpu | bright_down | 0.961 | 0.885 | 0.921 |
| gpu | blur | 0.984 | 0.439 | 0.607 |
| gpu | down640 | 0.958 | 0.662 | 0.783 |

Reading: precision stays high under every transform on gpu (0.86–0.98), but recall falls sharply for 90° rotation and blur. Most of the recall loss is missed tags, which fits the "lean towards missing" choice.

## Failure gallery (5 cases, `outputs/eval/gallery/`, against the human verdicts)
The gallery now uses the human verdicts. Causes come from looking at the crops and scores; they are readings, not experiments.
- case 006 (frame 1066, track 678, score 0.33): false positive. Two dark-clothed people overlap in the crop; a white object near them likely drew the tag score.
- case 010 (frame 1200, track 833, score 0.53): false positive. Dark top with a light patch on the shoulder; supported by a confirmed frame nearby.
- case 018 (frame 964, track 683, score 0.00): false positive from K2 filling, not from the detector. The person is motion-blurred and the frame sits between visible frames.
- case 083 (frame 845, track 564, score 0.33): false negative. The score is above t_low but no confirmed frame is within the link window.
- case 097 (frame 555, track 391, score 0.08): false negative. The tag is on a light shirt and the detector barely responds.
- The earlier AI-audited cases 013, 028, 032, 034 and 041 were AI errors: the human marked them visible.

## Open items
1. Threshold instability between folds (fold B at 0.30).
2. Rotation sensitivity: whole-frame 90° rotation hurts recall although tag crops were trained with ±180° rotation; cause not isolated (person detector on rotated frames is a candidate).
3. Gate 5 leftover: frame 903, track 601 (human-checked visible, score 0.69) is drawn without the yellow tag box. **Fixed after P7:** 601's padded crop found track 616's tag, so the two yellow boxes were drawn on the same spot. A shared tag now counts only for its owner (`DECISIONS.md` P7, "Shared tags").
4. Gap fill can mark a blurred frame with score 0 as visible (case 018).
