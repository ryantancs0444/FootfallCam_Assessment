# Decisions

One line per threshold or assumption, with its reason. Newest phases at the bottom.

## P0

- Python 3.11 venv, PyTorch 2.11.0+cu128 from the official index. Reason: the playbook requires sm_120 support on the RTX 5060 and forbids third-party builds. Verified.
- SAM 3 (`facebook/sam3`) licence accepted and `hf auth login` done by the user. Access checked by downloading `config.json` only (`scripts/check_sam3_access.py`). Verified GRANTED in P1.
- Windows without Developer Mode: the Hugging Face cache cannot use symlinks, so downloaded model files use more disk. Reason: a warning from `huggingface_hub`. Impact: SAM 3 weights (P2) will use more disk space. Mitigation if needed: enable Developer Mode, or set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to silence the warning.

## P1

- Person detector: YOLO26s (`yolo26s.pt`, Ultralytics assets v8.4.0), COCO-pretrained, class 0 only. Reason: the playbook's first choice. YOLO11s fallback not needed, because YOLO26s loaded.
- `imgsz=960`: playbook value for the person detector.
- `conf=0.25`: Ultralytics default, not tuned. Reason: P1 needs recall for small overhead people. Revisit if many false person boxes appear.
- Tracker: ByteTrack (`bytetrack.yaml`, Ultralytics defaults), `persist=True`. Reason: playbook.
- Device `0` (cuda:0) for the gpu profile.
- Frame indices are 0-based, in decoding order. Reason: matches `cv2.VideoCapture`.
- Crop padding: 15% of the box size on each side, clipped to the frame. Reason: playbook.
- Crop long side: 320 px. Reason: playbook.
- Crop sampling: every 2nd frame (`frame % 2 == 0`). Reason: playbook.
- Anchor matching: grayscale, `cv2.TM_CCOEFF_NORMED`, template scales 0.6 to 1.4 in steps of 0.05 (17 scales). The step is my choice; the playbook gives only the range.
- **Deviation:** the anchor search also tries templates rotated 180°. Reason: the spec says `pdf_img_2` is upside down, so an upright-only search could miss it. Every score is reported for both rotations, so the reader can see which one matched.
- Anchor threshold: score ≥ 0.6 (playbook). Scores below it are reported as they are, not forced.
- Known-negative window: tracks active within ±50 frames of an anchor (playbook).
- Same-person check (my addition): a candidate negative is flagged `suspect_same_person` if (a) its box overlaps the anchor track's box with IoU > 0.3 in a shared frame, or (b) within ±10 frames of the anchor frame its box centre is within 1.0 anchor-box heights of the anchor box centre. Reason: an ID switch can give the staff member a second track ID, and the white-shirt anchor track lasts only 3 frames, so (a) alone cannot catch it. Flagged tracks are excluded from negatives.
- `lap==0.5.14`: installed automatically by Ultralytics for ByteTrack during the P1 tracking run. Pinned in `requirements.txt`.

## P2

Set before the full spike run, after 6-crop smoke tests (smoke tests only checked that the code runs and that boxes land in the right place).

- Spike set: all frames of the two anchor tracks (564 hoodie, 352 white shirt) = 34 positives. The playbook says "about 60"; the anchor tracks are too short to reach that, so no extra positives were added. Negatives: 120 crops sampled with `random.Random(0)` from the 38 clean-negative tracks (2386 candidate crops).
- Positives are "likely", not verified: the tag may be hidden in some frames. Hit rate is computed only on positives whose template match scores ≥ 0.8 (reference tag box known).
- Reference tag box = the exemplar tag box mapped through the template match (`x + tx1·s`, `y + ty1·s`, …), not the whole match rectangle.
- Hit = top-scoring detection of the teacher has its centre inside the reference box grown by 50% per side, and its score ≥ threshold.
- Operating thresholds (fixed a priori, not tuned): OWLv2 0.3; YOLOE 0.25 (Ultralytics default conf); DINOv2 0.5 (cosine); template NCC 0.6 (same as the anchor threshold); SAM 3 0.5.
- Drop rule (playbook): false-positive rate > 20% or hit rate < 15%.
- **Deviation:** OWLv2 scores are computed here (`sigmoid(logits)`), not taken from `post_process_image_guided_detection`. The library rescales scores so the best box per image is 1.0, which makes a fixed threshold meaningless. NMS 0.3, top 10 per query.
- Teachers that use the exemplar boxes: OWLv2 and YOLOE get all three exemplars as queries and keep the best per crop. SAM 3 variant (b) uses all three exemplars in the same way.
- Model weights: `google/owlv2-base-patch16-ensemble`, `facebook/dinov2-small`, `facebook/sam3` (FP16), `yoloe-11l-seg.pt` (Ultralytics asset). YOLOE's VP predictor is `YOLOEVPSegPredictor` (the detect predictor failed on this seg model).
- Timing excludes model load (one warm-up crop first). `s/crop` is wall time per crop on this GPU.
- DINOv2 box size = the exemplar tag box (21×15 px in the frame) × the crop scale. Reason: the box needs a size, and the playbook gives none. Its cosine scores are low (about 0.25–0.32 on the smoke crops), so 0.5 may be above its usable range. The median scores are reported so this is visible.
- Template search: CLAHE, scales 0.5–2.0 (step 0.1) relative to the expected tag size in the crop (exemplar tag × crop scale), rotations every 30°.
- Caveat: template and SAM 3 exemplar variant use the same exemplar template as the reference, so their hit rates are optimistic. The false-positive rate is the fairer number.

## User decisions, 10 Dec (after the P0–P2 review); apply from P3

- Teachers: YOLOE (visual prompt) + SAM 3 exemplar-canvas variant, equal weights 1.0. OWLv2, template, DINOv2 and SAM 3 text are dropped. Reason: in the spike, these two are the only teachers with low false positives, and they never agreed on a non-staff person (`progress/review_p0_p2.md`).
- YOLOE prompts: pdf_img_1 (hoodie) **and** pdf_img_2 (white shirt), each prompt embedding computed once. SAM 3 exemplars: pdf_img_1 and pdf_img_2. Reason (user): "White-shirts can't be excluded."
- Multi-staff: the runtime must allow more than one staff member per frame. User: "two staff may come into frame simultaneously". So the "overlapping in time = different person = non-staff" rule is not enough on its own. Training negatives must be non-staff, unstitched, co-occurring with a staff track, **and** teacher-silent. Everything else is "unknown" and is not used as a negative.
- Track stitching: allowed only with a position check. User: "close within a 1% margin". Orchestrator interpretation, which the user can change: predicted centre vs actual centre ≤ 1% of the frame diagonal (≈12 px at 960×720), gap ≤ 10 frames, and no stitch if the match is ambiguous.
- Stitching tolerance (user, 10 Dec): **"1% per frame gap"**, i.e. tolerance = 1% of the frame diagonal × (gap + 1). Reason: the flat 1% found 0 stitches on this video, because tracker box jitter is larger than 12 px. The per-frame reading found 27, including 367→391, and 391 is the staff member per the review.
- Precision over recall. User: "Lean towards sometimes missing a faint tag (thinking from a real world security standpoint)". Operating thresholds are chosen on the validation fold for a precision target and reported on the other fold.
- Optional work kept: self-training, the full robustness set, the ~150-crop audit and the human check.

## P3 (10 Dec)
- Teachers run on lossless PNG crops (JPEG q95 roughly halves YOLOE's score on clear tags). Re-check on the 117 corrected negatives: both-teacher FP 0.
- New values from the plan, unchanged: low_threshold 0.10/0.30, silver_score 0.7, max_rel_shift 0.10, propagate_max_span_frames 12, hard_fraction 0.3, synthetic tag width 12-24 frame px × crop scale (clip 20-80), precision_target 0.95.
- Relative-centre distance is Euclidean in (u, v) units of the person box.
- Split (user, 10 Dec): **chain split** instead of the longest staff-free run. Reason: the staff-free run is 2 frames and 35 of 36 positives are after frame 816, so the gap and midpoint splits leave one fold with 1 positive (AP 0.04-0.11). Chains balanced 18/18 on positives, negative tracks balanced 898/898 on crops. Not a cross-outfit test.
- Threshold choice in the split comparison used min 5 predicted positives (the plan's 20 exceeds the 18 val positives).
- max_rel_shift 0.10 -> **0.15** (user, "Loosen and rebuild"). Reason: at 0.10 all 10 gold conflicts were on the real tag (person box changes shape). 0.15 and 0.20 gave the same counts; the smaller change was kept. Gold 28 -> 36, conflicts 10 -> 2.

## P4 (12 Dec)
- Fold models reused from the P3 split comparison (same chain dataset at max_rel_shift 0.15, same playbook settings). Final `all` model: 36 epochs (median best epoch of the folds), last.pt.
- t_A 0.30, t_B 0.68, **t_final 0.68** (config.yaml decision.t_high). Fold B flagged only by min_predicted_positives 20 (22 val positives); its precision is 1.00 at 0.68.
- Self-training: fold A kept (recall 0.045 → 0.136 at precision 1.00), fold B dropped; `all` not retrained. Candidate check used max_rel_shift 0.15 (the user's P3 value) instead of the plan's 0.10.
- No blur augmentation: albumentations is not installed.

## P5 (12 Dec)
- t_low = 0.4 x t_high = 0.272 (fraction chosen on validation, precision target 0.95; both folds chose 0.4, so the max is 0.4). Recorded in `config.yaml`.
- Multi-staff: visibility is per track; `staff_count` can exceed 1; no runtime stitching.
- Gap fill `max_gap = 3` kept (approved 9 Dec).

## P7 (13 Dec)
- Runs on this PC's GPU only (user, 13 Dec). `detect_staff.py`, `benchmark.py`, `robustness.py`, `evaluate.py` and `run_demo.ps1` have one profile, gpu.
- Several videos (user, 13 Dec): the labelling scripts take `--video-name NAME` and write to `data/videos/NAME/` and `runs/teachers/NAME/`; with no name they keep the original layout, so the sample's outputs did not move. `build_dataset.py --split video` pools videos, and each fold holds out one whole video. Reason: a held-out video is the honest test of a new camera; time-based or chain splits inside one video are not.
- Crop ids in a pooled dataset get a `<video>__` prefix, so track and frame numbers from different videos cannot collide.
- Shared tags (user, 13 Dec, "Ownership rule"): when two people's padded crops find the same tag in a frame (tag boxes IoU >= 0.5), only the person whose own box contains the tag centre keeps it (ties: nearest box centre); the others get score 0 and no tag box in that frame. Reason: frame 903, where track 601 was staff only because its 15% padding reached track 616's tag. Effect on the sample: 139 → 137 staff frames, 8 → 1 two-staff frames. In the human check, 5 crops of the neighbour (601, 833) moved from predicted positive to negative. Their "visible" verdicts are kept as recorded, so the check now reports them as misses, although the tag is the neighbour's. Precision 0.947 → 0.961.
