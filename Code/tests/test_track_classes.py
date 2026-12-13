"""Track class tests (P3 step 8). No K1 dependency."""
from src.autolabel.track_classes import chains_from_stitches, classify

FR = {1: set(range(0, 50)), 2: set(range(60, 90)), 3: set(range(10, 40)), 4: set(range(200, 210))}


def run(stitches, gold, teacher):
    chain_of = chains_from_stitches(stitches, list(FR))
    rows = classify(FR, chain_of, gold, teacher, yoloe_below=0.25, sam3_below=0.5)
    return {r["track_id"]: r["class"] for r in rows}


def test_track_with_gold_is_staff():
    assert run([], {1: 2}, {})[1] == "staff"


def test_stitched_partner_inherits_staff():
    assert run([{"a": 1, "b": 2}], {1: 1}, {})[2] == "staff"


def test_overlapping_silent_track_is_negative():
    # track 3 shares frames 10-39 with staff track 1 and is silent on all its crops
    assert run([], {1: 1}, {3: (0.1, 0.2)})[3] == "negative"


def test_overlapping_track_that_a_teacher_fires_on_is_unknown():
    assert run([], {1: 1}, {3: (0.4, 0.2)})[3] == "unknown"


def test_track_with_no_shared_frame_is_unknown():
    assert run([], {1: 1}, {4: (0.0, 0.0)})[4] == "unknown"


def test_two_staff_tracks_at_once_are_both_staff():
    # track 2 is staff through its own gold; it overlaps track 3 in no frame, so 3 is not a negative here
    cls = run([], {1: 1, 2: 1}, {})
    assert cls[1] == "staff" and cls[2] == "staff"
