"""A tag seen in two people's padded crops counts only for the person whose own box holds it (frame 903 case)."""
from src.decision.assemble import resolve_shared_tags


def test_frame_903_neighbour_tag_goes_to_owner():
    tag = (504, 521, 525, 540)
    row = {601: ((523, 394, 720, 579), 0.69, tag),           # tag centre x 514.5 is left of 601's box
           616: ((476, 456, 577, 614), 0.52, (505, 522, 524, 540))}
    out = resolve_shared_tags(row)
    assert out[616] == row[616]
    assert out[601] == ((523, 394, 720, 579), 0.0, None)


def test_separate_tags_unchanged():
    row = {1: ((0, 0, 100, 100), 0.8, (10, 10, 20, 20)), 2: ((200, 0, 300, 100), 0.7, (210, 10, 220, 20))}
    assert resolve_shared_tags(row) == row


def test_both_inside_nearest_centre_wins():
    # tag centre ~(65, 65): box 2's centre (90, 90) is farther than box 1's (50, 50), even though 2 scored lower
    row = {1: ((0, 0, 100, 100), 0.5, (60, 60, 70, 70)), 2: ((40, 40, 140, 140), 0.9, (61, 61, 71, 71))}
    out = resolve_shared_tags(row)
    assert out[1] == row[1] and out[2] == ((40, 40, 140, 140), 0.0, None)


def test_no_tag_boxes():
    row = {1: ((0, 0, 10, 10), 0.0, None)}
    assert resolve_shared_tags(row) == row
