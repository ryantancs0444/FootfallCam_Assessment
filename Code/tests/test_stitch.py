"""Stitch tests (P3 step 7). Frame size 960x720: diagonal 1200 px, 1% = 12 px."""
from src.autolabel.stitch import find_stitches, velocity

W, H = 960, 720


def track(frames_xy):
    """frames_xy: list of (frame, cx, cy)."""
    return list(frames_xy)


def still(f0, f1, x, y):
    return [(f, x, y) for f in range(f0, f1 + 1)]


def test_successor_within_fixed_tolerance_stitches():
    # A stands still at (100, 100) until frame 100. B starts at frame 101 (gap 0), 11 px away.
    tracks = {1: still(90, 100, 100, 100), 2: [(101, 111, 100)]}
    st = find_stitches(tracks, W, H, frac=0.01, mode="fixed")
    assert [(s["a"], s["b"]) for s in st] == [(1, 2)]


def test_successor_just_outside_fixed_tolerance_does_not_stitch():
    tracks = {1: still(90, 100, 100, 100), 2: [(101, 113, 100)]}
    assert find_stitches(tracks, W, H, frac=0.01, mode="fixed") == []


def test_two_qualifying_successors_refused():
    tracks = {1: still(90, 100, 100, 100), 2: [(101, 105, 100)], 3: [(102, 104, 102)]}
    assert find_stitches(tracks, W, H, frac=0.01, mode="fixed") == []


def test_b_starting_before_a_ends_is_not_stitched():
    tracks = {1: still(90, 100, 100, 100), 2: [(99, 100, 100)]}
    assert find_stitches(tracks, W, H, frac=0.01, mode="fixed") == []


def test_gap_of_eleven_is_not_stitched():
    # B first frame 112: gap = 112 - 100 - 1 = 11 > max_gap 10
    tracks = {1: still(90, 100, 100, 100), 2: [(112, 100, 100)]}
    assert find_stitches(tracks, W, H, frac=0.01, mode="fixed") == []


def test_per_frame_tolerance_grows_with_gap():
    # gap 4 -> tolerance = 12 px x (4 + 1) = 60 px
    tracks_in = {1: still(90, 100, 100, 100), 2: [(105, 159, 100)]}   # 59 px
    tracks_out = {1: still(90, 100, 100, 100), 2: [(105, 161, 100)]}  # 61 px
    assert len(find_stitches(tracks_in, W, H, frac=0.01, mode="per_frame")) == 1
    assert find_stitches(tracks_out, W, H, frac=0.01, mode="per_frame") == []


def test_velocity_uses_rows_not_frame_numbers_when_frames_have_holes():
    # Frames 10, 11, 13, 14, 16: velocity = (x at 16 - x at 10) / (16 - 10)
    rows = [(10, 0.0, 0.0), (11, 1.0, 0.0), (13, 3.0, 0.0), (14, 4.0, 0.0), (16, 6.0, 0.0)]
    vx, vy = velocity(rows, velocity_frames=5)
    assert vx == 1.0
    assert vy == 0.0


def test_single_row_track_has_zero_velocity():
    assert velocity([(5, 3.0, 3.0)]) == (0.0, 0.0)
