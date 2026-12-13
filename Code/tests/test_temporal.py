"""Temporal check tests (P3 step 9). No K1 dependency."""
from src.autolabel.temporal import mark_gold, propagate, rel_centre, silver_status


def test_rel_centre_is_relative_to_person_box():
    # person (100, 100)-(200, 300): 100 wide, 200 tall; tag centre (150, 200) -> u 0.5, v 0.5
    assert rel_centre((145, 195, 155, 205), (100, 100, 200, 300)) == (0.5, 0.5)


def test_two_golds_far_apart_within_window_conflict():
    golds = [{"frame": 10, "rel": (0.5, 0.5)}, {"frame": 12, "rel": (0.9, 0.5)}]
    mark_gold(golds, window=3, max_shift=0.10)
    assert [g["tier"] for g in golds] == ["gold_conflict", "gold_conflict"]


def test_gold_without_conflict_is_kept():
    golds = [{"frame": 10, "rel": (0.5, 0.5)}, {"frame": 12, "rel": (0.52, 0.5)}]
    mark_gold(golds, window=3, max_shift=0.10)
    assert [g["tier"] for g in golds] == ["gold", "gold"]


def test_silver_next_to_kept_gold_is_accepted_otherwise_rejected():
    gold = [{"frame": 10, "rel": (0.5, 0.5), "tier": "gold"}]
    near = {"frame": 12, "rel": (0.55, 0.5)}
    far = {"frame": 20, "rel": (0.5, 0.5)}
    silver_status([near, far], gold, window=3, max_shift=0.10)
    assert near["tier"] == "silver" and far["tier"] == "silver_rejected"


def test_propagation_fills_a_crop_between_two_golds_from_a_low_detection():
    g1 = {"frame": 10, "rel": (0.2, 0.5)}
    g2 = {"frame": 14, "rel": (0.6, 0.5)}
    between = [{"frame": 12}]           # midpoint target is (0.4, 0.5)
    dets = [{"frame": 12, "rel": (0.41, 0.5), "box": (1, 2, 3, 4), "teacher": "yoloe"},
            {"frame": 12, "rel": (0.9, 0.9), "box": (9, 9, 9, 9), "teacher": "sam3"}]
    out = propagate(between, [g1, g2], dets, window_span=12, max_shift=0.10)
    assert len(out) == 1 and out[0]["box"] == (1, 2, 3, 4) and out[0]["tier"] == "propagated"


def test_no_propagation_across_a_span_longer_than_12_frames():
    g1 = {"frame": 0, "rel": (0.2, 0.5)}
    g2 = {"frame": 20, "rel": (0.2, 0.5)}
    between = [{"frame": 10}]
    dets = [{"frame": 10, "rel": (0.2, 0.5), "box": (0, 0, 1, 1), "teacher": "yoloe"}]
    assert propagate(between, [g1, g2], dets, window_span=12, max_shift=0.10) == []
