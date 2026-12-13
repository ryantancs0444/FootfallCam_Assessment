"""P5 step 5: several staff in one frame, and one row per staff per frame."""
from src.decision.assemble import build_rows, visibility

T_HIGH, T_LOW, WIN, GAP = 0.68, 0.30, 5, 3


def obs(frames, score, box=(0.0, 0.0, 10.0, 20.0)):
    return [(f, box, score) for f in frames]


def test_two_staff_same_frames_two_rows_each():
    track_obs = {1: obs([0, 1, 2], 0.9), 2: obs([0, 1, 2], 0.9, (20.0, 0.0, 30.0, 20.0))}
    vis = visibility(track_obs, T_HIGH, T_LOW, WIN, GAP)
    frame_rows, staff_rows = build_rows(3, 25.0, track_obs, vis)
    assert all(r["staff_count"] == 2 for r in frame_rows)
    assert len(staff_rows) == 6
    assert all(r["staff_present"] == 1 for r in staff_rows)


def test_one_visible_one_not_gives_one_row_per_frame():
    track_obs = {1: obs([0, 1], 0.9), 2: obs([0, 1], 0.0, (20.0, 0.0, 30.0, 20.0))}
    vis = visibility(track_obs, T_HIGH, T_LOW, WIN, GAP)
    frame_rows, staff_rows = build_rows(2, 25.0, track_obs, vis)
    assert [r["staff_count"] for r in frame_rows] == [1, 1]
    assert len(staff_rows) == 2
    assert all(r["track_id"] == 1 for r in staff_rows)


def test_no_staff_gives_one_empty_row_per_frame():
    track_obs = {1: obs([0, 1], 0.0)}
    vis = visibility(track_obs, T_HIGH, T_LOW, WIN, GAP)
    frame_rows, staff_rows = build_rows(2, 25.0, track_obs, vis)
    assert [r["staff_present"] for r in frame_rows] == [0, 0]
    assert len(staff_rows) == 2
    assert all(r["staff_present"] == 0 and r["track_id"] == "" for r in staff_rows)
