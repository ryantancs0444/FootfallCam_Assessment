# Phase P2: teacher spike (10 Dec 2026)

**Status:** spike run and metrics done. Stopped at Gate 2 for approval of the teacher set. Nothing pushed.

## Done

| Step | Result |
|---|---|
| Spike set | 34 positives (every frame of anchor tracks 564 and 352) + 120 negatives (seed 0, from 38 clean-negative tracks) |
| T1 OWLv2 | `runs/spike/owlv2.csv`, 1.02 s/crop |
| T2 YOLOE (yoloe-11l-seg, visual prompts) | `runs/spike/yoloe_vp.csv`, 1.51 s/crop |
| T3 DINOv2-small | `runs/spike/dino.csv`, 0.03 s/crop |
| T4 Template (CLAHE + NCC) | `runs/spike/template.csv`, 1.07 s/crop |
| T5 SAM 3, (a) text "name badge" and (b) exemplar boxes on a side-by-side canvas | `runs/spike/sam3.csv`, 1.44 s/crop for both variants |
| Metrics and grids | `runs/spike/spike_table.md`; grids in `docs/figures/p2_grid_*.jpg` |

## Commands

```powershell
.\.venv\Scripts\python.exe scripts\run_spike.py --video "D:\3. Learning AI\Specifications\sample.mp4"
.\.venv\Scripts\python.exe scripts\spike_report.py
```

## Results

Thresholds were fixed before the full run (DECISIONS.md, P2). Only **3 of the 34 positives** have a reference tag (template score ≥ 0.8), so every hit rate below is based on 3 crops. Treat them as indicative only.

| Teacher | Threshold | Hit rate | FP rate | Median top score, pos / neg | s/crop | Verdict |
|---|---|---|---|---|---|---|
| OWLv2 (best of 3 queries) | 0.3 | 0.33 (1/3) | 1.00 (120/120) | 0.81 / 0.89 | 1.02 | drop |
| YOLOE (best of 3 prompts) | 0.25 | 0.67 (2/3) | 0.03 (3/120) | 0.54 / 0.01 | 1.51 | keep |
| DINOv2 | 0.5 | 0.00 (0/3) | 0.00 (0/120) | 0.27 / 0.31 | 0.03 | drop |
| Template | 0.6 | 0.67 (2/3) | 1.00 (120/120) | 0.94 / 0.80 | 1.07 | drop |
| SAM 3 (a) text | 0.5 | 0.00 (0/3) | 0.00 (0/120) | 0.26 / 0.02 | 1.44 (shared) | drop |
| SAM 3 (b) exemplar | 0.5 | 0.67 (2/3) | 0.03 (4/120) | 0.81 / 0.19 | 1.44 (shared) | keep |

Per-query detail for OWLv2 and YOLOE is in `runs/spike/spike_table.md`. YOLOE's usable query is pdf_img_1 (hit 2/3, FP 3/120). Its other two queries do not contribute.

## Recommendation (for Gate 2)

- **Keep:** YOLOE (pdf_img_1 query), SAM 3 exemplar variant (b). Both have FP ≤ 3%, and both hit 2 of the 3 reference positives.
- **Drop:** OWLv2 (FP 100% at 0.3), Template (FP 100% at 0.6), DINOv2 (no hits at 0.5), SAM 3 text (no hits at 0.5).
- **Weights:** not set. The sample is too small to weight teachers by accuracy. Equal weights for the two kept teachers is the default, to be confirmed at the gate.

## Problems and caveats

1. **Only 3 reference positives.** The hit rates are not statistically meaningful. The spec's "about 60" positives was not reachable, because the two anchor tracks total 34 frames. Gate 2 should decide whether to accept this, or to build more positives from the template matches at lower thresholds.
2. **Template reference bias.** The reference tag comes from the template match, so T4 and SAM 3 (b) are not independent of it. Their hit rates are optimistic. The FP rate is the fairer comparison.
3. **OWLv2 scores.** The library's image-guided post-process rescales scores so the best box per image is 1.0. I replaced it with `sigmoid(logits)` (DECISIONS.md, P2). With that change OWLv2 still gives FP 100%.
4. **DINOv2 score scale.** Cosine peaks sit around 0.27–0.31, so the 0.5 threshold may be above its usable range. The median scores show this, but it is a threshold choice, not a verdict on the model.
5. **Timing** excludes model load and is measured on the RTX 5060.
6. **Crop coverage.** The spike uses positives every frame and negatives every 2nd frame.
7. **Schedule.** P2 was planned for 9 Dec, and P3 for 10 Dec. This run started on 10 Dec, so P3 falls on 11 Dec and the code freeze is 18:00 MYT that day.

## Artifacts

| Path | Git | Contents |
|---|---|---|
| `runs/spike/spike_index.csv` | ignored | crop list, labels, transforms, reference boxes |
| `runs/spike/crops/` | ignored | positive crops |
| `runs/spike/<teacher>.csv` | ignored | raw detections, top 10 per variant per crop |
| `runs/spike/timing.json` | ignored | seconds per teacher |
| `runs/spike/spike_table.md` | ignored | metrics table |
| `docs/figures/p2_grid_*.jpg` | committed | 6×6 top-detection grids, one per teacher group |

## Gate 2 checklist

- [x] Spike table and grids produced
- [ ] **Approval needed:** teacher set (keep YOLOE pdf_img_1 and SAM 3 exemplar; drop OWLv2, template, DINOv2, SAM 3 text)
- [ ] **Approval needed:** whether 3 reference positives is enough, or more positives should be built before P3

## Questions for the orchestrator

1. Accept the teacher set above, with equal weights for YOLOE and SAM 3 (b)?
2. Accept 3 reference positives as the spike evidence, or should more positives be built?
3. Accept dropping the template teacher despite its 0.67 hit rate, given FP 100% at its threshold?
