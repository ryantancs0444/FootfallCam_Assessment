"""K3 tests (metrics)."""
import math

from src.eval.metrics import frame_metrics, segments_from_flags, xy_error


def test_perfect():
    m = frame_metrics({1: True, 2: False}, {1: True, 2: False})
    assert m["precision"] == m["recall"] == m["f1"] == m["accuracy"] == 1.0


def test_known_counts():
    pred = {0: True, 1: True, 2: True, 3: True, 4: False, 5: False, 6: False, 7: False, 8: False, 9: False}
    truth = {0: True, 1: True, 2: True, 3: False, 4: False, 5: False, 6: False, 7: True, 8: True, 9: False}
    m = frame_metrics(pred, truth)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 2, 4)
    assert abs(m["precision"] - 0.75) < 1e-9
    assert abs(m["recall"] - 0.6) < 1e-9
    assert abs(m["f1"] - 2 / 3) < 1e-9
    assert abs(m["accuracy"] - 0.7) < 1e-9


def test_no_predicted_positives():
    m = frame_metrics({1: False, 2: False}, {1: True, 2: False})
    assert m["precision"] == 0.0


def test_only_common_frames():
    m = frame_metrics({1: True, 2: True}, {2: True, 3: False})
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 0, 0, 0)


def test_segments_basic():
    assert segments_from_flags({1: True, 2: True, 3: False, 4: True}) == [(1, 2), (4, 4)]


def test_segments_missing_frame_breaks():
    assert segments_from_flags({1: True, 2: True, 4: True}) == [(1, 2), (4, 4)]


def test_segments_empty():
    assert segments_from_flags({}) == []


def test_xy_345():
    r = xy_error({1: (0, 0)}, {1: (3, 4)})
    assert abs(r["mean"] - 5.0) < 1e-9


def test_xy_within():
    r = xy_error({1: (0, 0), 2: (0, 0)}, {1: (3, 4), 2: (0, 50)}, within_px=30)
    assert r["pct_within"] == 50.0


def test_xy_empty():
    r = xy_error({}, {})
    assert r["n"] == 0 and math.isnan(r["mean"])
