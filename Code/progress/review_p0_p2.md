# Opus review: P0 to P2 (10 Dec 2026, 09:46 MYT)

**Verdict: on track, with one real problem to fix before P3.** P0 and P1 are sound. P2's teacher choice (YOLOE + SAM 3 exemplar) is right, but for a different reason than the P2 report gives. The "known negatives" rule from P1 is wrong in a way that matters for P3.

All crop verdicts below come from me looking at the images. They are **AI-reviewed**, not ground truth.

## Schedule

| Phase | Planned | Actual | Status |
|---|---|---|---|
| P0 | 9 Dec | 9 Dec 12:36 | done |
| P1 | 9 Dec | 9 Dec 17:08 | done |
| P2 | 9 Dec evening | 10 Dec 01:17 | done, waiting at Gate 2 |
| P3, P4, P5 | 10 Dec | not started | today |
| P6, P7 | 11 Dec (freeze 18:00) | | |

About half a night behind, which is recoverable. P3 runtime is the risk (see "Speed" below).

## What is right

- Environment: CUDA on the RTX 5060 verified (sm_120), pinned requirements, no third-party builds.
- Exemplars, video facts (1341 / 25 fps / 960×720) and the crop→frame transform were all checked, not assumed.
- Both anchors are real. I checked the images: frame 860 is the hoodie staff member with the tag, and frame 506 is the white-shirt staff member.
- The P2 code is reasonable, and two bugs were caught and fixed during the run: the reference box mapping, and OWLv2's rescaled scores.
- No hand labels, no frame numbers in `src/`, no push without "push". The rules were followed.

## The problem: some "known negatives" are the staff member

P1 marks every other track within ±50 frames of an anchor as a known negative. The idea is that nobody else wears a tag. But ByteTrack splits the staff member into **many short tracks** (77 of 180 tracks are under 10 frames). So some of those "other tracks" are the same person under a new ID.

Evidence (`docs/figures/p2_review_false_positives.jpg`): of SAM 3's 4 "false positives" on negatives, **3 are the staff member with the tag clearly visible**.

| Crop | Track span (frames) | What it shows | Verdict |
|---|---|---|---|
| `neg_616_896` | 883–903 (starts just after anchor track 564 ends at 861) | black hoodie, tag with 3 bars visible | **staff, mislabelled** |
| `neg_391_558` | 551–605 (after anchor track 352) | white shirt, tag visible | **staff, mislabelled** |
| `neg_324_464` | 445–472 (before anchor track 352) | white shirt, tag on chest | **staff, mislabelled** |
| `neg_531_914` | 802–1340 (runs at the same time as 564) | another person | real false positive |
| `neg_601_936` (YOLOE) | 857–949 (runs at the same time as 564) | another person | real false positive |
| `neg_116_260`, `neg_116_262` (YOLOE) | | seated person, laptop area | real false positives |

The two unresolved P1 peaks are also the staff member: frame 1118 (hoodie, tag clearly visible) and frame 429 (white shirt).

### Corrected spike numbers (117 true negatives)

| Teacher | Real false positives | Agrees with the other kept teacher on positives |
|---|---|---|
| YOLOE (pdf_img_1) | 3/117 (2.6%) | 10 of 34 positives: both fire, in the same place |
| SAM 3 (b) exemplar | 1/117 (0.9%) | (same 10) |
| Both together | **0/117** | |

This is a stronger case for the teacher set than the P2 hit rate, which rests on only 3 reference crops. **When YOLOE and SAM 3 (b) both fire in the same place, it was never a non-staff person in the spike set.** That is exactly what K1 (consensus) should exploit.

## Gate 2 recommendation

1. **Approve** YOLOE (pdf_img_1 prompt only) and SAM 3 (b) exemplar as the teachers. Drop OWLv2, template, DINOv2 and SAM 3 text. Equal weights to start; K1 decides how they combine.
2. **Accept** the small reference set. The agreement result above is the better evidence; P6's audit will measure the real accuracy.

## Changes needed in P3 (before running at scale)

1. **New negative rule (structural, no hand labels):** a track is a safe negative only if it **overlaps in time** with a confirmed staff track, because two boxes at the same moment are two different people. Drop the "±50 frames" rule. Tracks that never overlap a staff track are "unknown" and are excluded from negatives.
2. **Track stitching:** treat tracks where both teachers agree, and that do not overlap in time, as the same staff person. This gives far more positives than the 34 in the spike (for example tracks 616, 324, 391 and the frame 1118 region).
3. **Speed** (otherwise P3 takes about 3.7 h on 4576 crops):
   - YOLOE: use only the pdf_img_1 prompt and compute the visual-prompt embedding once, not per crop.
   - SAM 3: drop the text variant and the pdf_img_0 exemplar (2 forward passes instead of 4).
   - Expected: about 1.5 h in total. Run in the background with a log file, as the playbook says.
4. Record these in DECISIONS.md under P3.

## Minor notes

- The DINOv2 0.5 threshold was above its score range. That's fine: it is dropped anyway.
- The spike's "hit rate" used the whole-person template as the reference. It is weak evidence and is now superseded by the agreement result.
- `progress/phase_2.md` stays as written; this file is the correction.
