"""Label tests (P3 step 6): candidates, merging and the K1-based label tiers."""
from src.autolabel.labels import CFG, candidates_for_crop, label_crop, merge_same_teacher


def row(teacher, variant, score, box):
    return {"teacher": teacher, "variant": variant, "score": score, "box": box}


def test_merge_same_teacher_keeps_one_box_per_location():
    rows = [row("yoloe", "pdf_img_1", 0.5, (0, 0, 10, 10)), row("yoloe", "pdf_img_2", 0.3, (1, 0, 11, 10))]
    kept = merge_same_teacher(rows, iou_thr=0.3)
    assert len(kept) == 1 and kept[0]["score"] == 0.5


def test_candidates_drop_rows_below_operating_threshold():
    rows = [row("yoloe", "pdf_img_1", 0.2, (0, 0, 10, 10)),   # below 0.25: dropped
            row("sam3", "pdf_img_1", 0.9, (0, 0, 10, 10))]
    cands = candidates_for_crop(rows, CFG)
    assert [c.teacher for c in cands] == ["sam3"]


def test_sam3_pdf_img_1_pdf_img_2_and_yoloe_on_one_tag_gives_one_gold():
    # Same tag box from three prompts/exemplars: YOLOE counts once, SAM 3 counts once -> one gold label.
    rows = [row("sam3", "pdf_img_1", 0.9, (10, 10, 20, 20)),
            row("sam3", "pdf_img_2", 0.8, (10, 10, 20, 20)),
            row("yoloe", "pdf_img_1", 0.3, (10, 10, 20, 20))]
    keep, labels = label_crop(candidates_for_crop(rows, CFG), CFG)
    assert keep is not None and keep.tier == "gold"
    assert sum(1 for l in labels if l.tier == "gold") == 1


def test_gold_is_kept_over_a_higher_scoring_silver_on_the_same_crop():
    # Gold: YOLOE 0.3 + SAM 3 0.5 on the tag. Silver: SAM 3 0.9 elsewhere on the person.
    rows = [row("yoloe", "pdf_img_1", 0.3, (10, 10, 20, 20)),
            row("sam3", "pdf_img_1", 0.5, (10, 10, 20, 20)),
            row("sam3", "pdf_img_2", 0.9, (100, 100, 110, 110))]
    keep, labels = label_crop(candidates_for_crop(rows, CFG), CFG)
    assert keep is not None
    assert keep.tier == "gold"
