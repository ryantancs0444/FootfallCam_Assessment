"""K2 tests (per-track hysteresis).
Command: .\.venv\Scripts\python.exe -m pytest tests\test_hysteresis.py -q
"""
import pytest

from src.decision.hysteresis import tag_visible_per_frame


def test_all_high():
    out = tag_visible_per_frame([1, 2, 3], [0.9, 0.9, 0.9])
    assert out == {1: True, 2: True, 3: True}


def test_all_zero():
    out = tag_visible_per_frame([1, 2, 3], [0.0, 0.0, 0.0])
    assert out == {1: False, 2: False, 3: False}


def test_isolated_low_not_visible():
    out = tag_visible_per_frame([1, 2, 3], [0.0, 0.3, 0.0])
    assert out[2] is False


def test_low_next_to_high_visible():
    out = tag_visible_per_frame([1, 2], [0.9, 0.3])
    assert out == {1: True, 2: True}


def test_window_edge():
    # confirmed at 10; a low score exactly 5 away is supported, 6 away is not (max_gap=0 so no fill)
    out = tag_visible_per_frame([10, 15], [0.9, 0.3], link_window=5, max_gap=0)
    assert out[15] is True
    out = tag_visible_per_frame([10, 16], [0.9, 0.3], link_window=5, max_gap=0)
    assert out[16] is False


def test_gap_fill_small():
    out = tag_visible_per_frame([1, 2, 3, 4], [0.9, 0.0, 0.0, 0.9], max_gap=3)
    assert out == {1: True, 2: True, 3: True, 4: True}


def test_gap_not_filled_large():
    frames = [1, 2, 3, 4, 5, 6, 7]
    scores = [0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9]   # gap of 5 frames
    out = tag_visible_per_frame(frames, scores, max_gap=3)
    assert [out[f] for f in range(2, 7)] == [False] * 5


def test_gap_fill_disabled():
    out = tag_visible_per_frame([1, 2, 3, 4], [0.9, 0.0, 0.0, 0.9], max_gap=0)
    assert out == {1: True, 2: False, 3: False, 4: True}


def test_no_fill_at_edges():
    out = tag_visible_per_frame([1, 2, 3, 4, 5], [0.0, 0.0, 0.9, 0.0, 0.0])
    assert out == {1: False, 2: False, 3: True, 4: False, 5: False}


def test_frames_with_holes():
    # 11 and 20 are neighbours in the list but 8 frame numbers apart: no fill between them
    out = tag_visible_per_frame([10, 11, 20, 21], [0.9, 0.0, 0.0, 0.9], link_window=0, max_gap=3)
    assert out == {10: True, 11: False, 20: False, 21: True}


def test_worked_example():
    frames = [10, 11, 12, 13, 14, 15, 16, 17, 30, 31, 40]
    scores = [0.1, 0.3, 0.9, 0.0, 0.0, 0.3, 0.8, 0.1, 0.3, 0.6, 0.3]
    assert tag_visible_per_frame(frames, scores) == {
        10: False, 11: True, 12: True, 13: True, 14: True, 15: True,
        16: True, 17: False, 30: True, 31: True, 40: False}


def test_empty():
    assert tag_visible_per_frame([], []) == {}


def test_length_mismatch():
    with pytest.raises(ValueError):
        tag_visible_per_frame([1, 2], [0.5])
