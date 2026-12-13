# Staff name-tag detection: write-up

## 1. Problem and definition

The task: in an overhead fisheye clip (960×720, 25 fps, 1341 frames), find the frames where a staff member is present and give their (x, y) position. The PDF says a person is staff *if they wear a staff name tag*. I use a stricter, checkable reading: **a person is staff in a frame only if their tag is visible in that frame.** If the tag faces away or is hidden, that frame does not count.

**Assumptions.**
- **Broken or partial tags:** a tag counts as visible if a recognisable part of it is visible (roughly 40% of its area, or at least 2 of its bars). Very faint fragments may be missed. That is accepted: precision comes first, because a false "staff" call is worse for security than a missed frame.
- **Several staff:** more than one staff member can be in a frame. Visibility is decided per tracked person.
- **No hand labels:** every training label comes from models, the two PDF exemplars, synthetic tags or temporal rules. The only human input is a 10-minute yes/no check of the *outputs*, used for evaluation, not training.
- **Position:** (x, y) is the centre of the person's box in frame pixels.

## 2. Pipeline

```mermaid
flowchart LR
  V[Video] --> P[Person detector<br/>YOLO26s + ByteTrack]
  P --> C[Padded person crops]
  C --> T[Tag detector<br/>YOLO26n, 1 class]
  T --> K2[K2 per-track hysteresis<br/>t_high / t_low / gap fill]
  K2 --> O[frames.csv, segments.csv,<br/>annotated video, plots]
  subgraph Training only
    X[PDF exemplars] --> TE[Teachers: YOLOE visual prompt<br/>+ SAM 3 exemplar]
    TE --> K1[K1 consensus + tiers<br/>+ track stitching]
    K1 --> D[Dataset: real + synthetic tags<br/>+ teacher-silent negatives]
    D --> S[Student training, self-training]
  end
  S -.weights.-> T
```

**Run time.** The person detector tracks everyone. Each person crop (padded by 15%) gets a tag score, which is the highest tag confidence in the crop. When people overlap, one person's padded crop can reach a neighbour's tag. If two people's crops find the same tag in a frame, it counts only for its owner: the person whose own (unpadded) box holds the tag centre. **K2** turns the per-frame scores of one track into visible/not visible:
- a score ≥ `t_high` (0.68) is visible;
- a score ≥ `t_low` (0.272) is visible only if a confirmed frame of the same track is within 5 frames;
- gaps of 3 frames or fewer between visible frames are filled.

## 3. Labels without hand labelling

1. **Anchors.** Template matching finds the two PDF exemplars in the video (frames 860 and 506). The anchors locate the staff tracks for the teacher spike, and later serve as a structural check of the output.
2. **Teachers.** Five teacher families were tried on a 154-crop spike (34 likely positives, 120 negatives).
   - **Kept:** YOLOE (visual prompt) had a 3% false-positive rate and SAM 3 (exemplar) had 3%.
   - **Dropped:** OWLv2 and template matching fired on every negative; DINOv2 and SAM 3 (text prompt) fired on nothing.
3. **K1 consensus.**
   - **gold:** both teachers agree (IoU) on the same crop.
   - **silver:** one teacher agrees with high confidence, confirmed at a consistent position on the person box elsewhere on the track.
   - Track fragments are stitched only when the position error is ≤ 1% of the frame diagonal per frame of gap.
   - **Negatives:** non-staff tracks that co-occur with staff and on which both teachers stay silent. Everything else is "unknown" and is not used.
4. **Dataset.** 44 real positives, one synthetic pasted tag per real positive, and 3× negatives (30% hard).
5. **Student.** A one-class YOLO26n at 320 px, with ±180° rotation, flips, brightness, scale and random-erasing augmentation. It was trained on two folds (staff chains split 50/50) plus one self-training round.

**Broken tags** are covered by erasing and brightness augmentation, by synthetic tags and by K2's `t_low` link to clear frames nearby. Gap fill covers motion blur.

## 4. Runtime on the GPU

| stage | model | setting |
|---|---|---|
| person detection + tracking | YOLO26s + ByteTrack | 960 px, every frame |
| tag detection | YOLO26n (1 class, PyTorch) | 320 px per padded person crop |
| decision | K2 hysteresis | per track, no model |

- **Speed on an RTX 5060:** 24 ms/frame end to end (≈ 41 fps), against the video's 25 fps, so it runs faster than real time. Model time alone is 19.9 ms/frame (person 9.5 ms, tag 9.9 ms). The whole sample takes about 35 s including model loading.
- **One command:** `scripts\detect_staff.py --video PATH --profile gpu`. It writes per-frame CSVs, staff segments, an annotated video, a timeline and trajectories.

## 5. Results

| evidence | precision (95% CI) | recall | n |
|---|---|---|---|
| **Human-checked crops** (stratified) | **0.961 (0.868–0.989)** | not estimated (stratified) | 127 decided, 8 unsure |
| Random predicted-negative crops, human-checked | — | 1 of 44 had a visible tag | 44 |
| Held-out pseudo-labels, fold A at the other fold's threshold | 1.000 | 0.500 | 22 positives |
| Held-out pseudo-labels, fold B at the other fold's threshold | 0.202 | 0.909 | 22 positives |

- **Sample run:** 137 of 1341 frames have staff. In 1 frame two staff are present at once. Anchor frame 860 is detected; anchor frame 506 (white shirt, a single clear frame) is missed.
- **Ablation** on held-out fold A, recall at precision 1.0:
  - single threshold: 0.136;
  - with hysteresis: 0.500;
  - with gap fill as well: 0.500 (gap fill adds nothing on crops sampled every 2nd frame).
- **Robustness**, F1 against the original run:
  - holds up for mirror (0.90), brightness ±30% (0.93–0.94) and 180° rotation (0.83);
  - drops for 90° rotation (0.45), blur (0.61) and 640×480 input (0.79);
  - precision stays ≥ 0.86 under every transform, so the system fails by missing, not by false alarms.
- **Figures:** `docs/figures/p7_timeline_gpu.png` (staff presence over time) and `docs/figures/p7_trajectory_gpu.png` (staff paths).
- **Shared-tag fix:** in 4 frames two overlapping people were both credited with one tag (frame 903: tracks 601 and 616; frames 1202–1204: tracks 833 and 830). The ownership rule above removed those duplicates. Five human-checked crops changed from predicted staff to not staff. The checker had marked them "visible", but the tag in each crop belongs to the neighbour, so I count them as correct removals and the precision above uses the 51 crops still predicted staff (49 correct).
- **Failure cases** against the human verdicts:
  - false positives: overlapping dark-clothed people; a light shoulder patch; a blurred frame filled in by K2;
  - false negatives: a tag score just above `t_low` with no clear frame nearby; a tag on a light shirt that the detector barely sees.

## 6. Limitations

- **One video:** everything was trained, tuned and checked on the single sample clip. Accuracy on other cameras, lighting or tag designs is unknown until a second video is labelled and audited (section 7).
- **Small label set:** about 44 real positive crops, almost all from the hoodie outfit, with one white-shirt frame. The two folds disagree on the threshold (0.30 vs 0.68), so `t_high` = 0.68 is a cautious choice, not a precise one.
- **Pseudo-labels, not ground truth:** the held-out numbers measure agreement with pseudo-labels. Only the 135-crop human check is independent, and it is stratified, so recall is not known.
- **Rotation and blur:** sensitive to whole-frame 90° rotation and blur, even though the tag crops were trained with ±180° rotation. The cause is not isolated: it may be the person detector and tracker on a rotated frame. Training had no blur augmentation (albumentations was not installed).
- **Tracking:** ID switches split one person into several tracks, and K2 does not link across them at run time.

## 7. More videos and scaling

**Implemented: several videos in one model.** The labelling scripts (tracking, crops, anchors, teachers, K1 labels, grids) take `--video-name NAME` and write that video's data to `data/videos/NAME/`, so videos are labelled side by side without overwriting each other. Without the option, the original single-video layout is used, so the sample's outputs did not move. `build_dataset.py --split video --videos sample NAME` pools the labelled crops of every video, and each fold validates on one whole video it never trained on. That turns "does it work on a new camera?" into a measured number instead of a guess.

- **How it was checked:** the sample was labelled a second time under a new name. Its tracks, crops, labels and label statistics came out byte-identical to the original, and the two-video dataset had the expected counts (44 + 44 positives). The original chain dataset rebuilds byte-identically.
- **Not done yet:** it has not been run on a real second video. Training on the merged dataset works as before, and the threshold scripts (`t_high`, `t_low`, self-training) take `--split video`. They ran on the sample plus a relabelled copy of it, which shows the scripts work, not what accuracy to expect.

**Further steps for a few hundred videos:**
- **More teachers and agreement rules:** add teachers and require agreement across them. With many videos, gold labels grow without hand labels.
- **Active learning:** send only the borderline crops (scores between `t_low` and `t_high`) to a short human check, and retrain on those.
- **Fisheye calibration:** undistort or use rotation-aware crops, so tags appear at consistent angles and sizes.
- **3D sensor depth:** if the cameras have depth, use height above the floor to separate people and the tag plane, which helps with overlaps.
- **Batch processing:** run the person detector once per video and cache the crops; the tag model and K2 are cheap to re-run with new thresholds. The teachers are the slow part (about 1–1.5 s per crop), so they run once per new video, not per retrain.

## 8. Why not RAG or TensorFlow

- **RAG** retrieves documents for a language model. There is nothing to retrieve when looking for a 15-pixel tag. Its useful core, embedding similarity, was tested as the DINOv2 teacher and dropped.
- **TensorFlow** would work, but Ultralytics and SAM 3 are PyTorch-first, so one framework covers the teachers, training and the runtime.
