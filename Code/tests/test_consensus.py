"""K1 tests (consensus voting).
Command: .\.venv\Scripts\python.exe -m pytest tests\test_consensus.py -q
"""
import pytest

from src.autolabel.consensus import TeacherBox, fuse_teacher_boxes, iou

W = {"yoloe": 1.0, "sam3": 1.0}


# ---- iou ----

def test_iou_identical():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_iou_disjoint():
    assert iou((0, 0, 10, 10), (100, 100, 110, 110)) == pytest.approx(0.0)


def test_iou_half_overlap():
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150, abs=1e-6)


def test_iou_touching_edges():
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == pytest.approx(0.0)


def test_iou_zero_area_box():
    assert iou((5, 5, 5, 5), (0, 0, 10, 10)) == pytest.approx(0.0)


# ---- fuse_teacher_boxes ----

def test_two_teachers_agree_gives_gold():
    cands = [TeacherBox("yoloe", (0, 0, 10, 10), 0.9),
             TeacherBox("sam3", (1, 0, 11, 10), 0.8)]
    labels = fuse_teacher_boxes(cands, W)
    assert len(labels) == 1
    assert labels[0].tier == "gold"
    assert labels[0].votes == 2


def test_single_confident_teacher_gives_silver():
    cands = [TeacherBox("sam3", (0, 0, 10, 10), 0.8)]
    labels = fuse_teacher_boxes(cands, W)
    assert len(labels) == 1
    assert labels[0].tier == "silver"


def test_single_weak_teacher_dropped():
    cands = [TeacherBox("sam3", (0, 0, 10, 10), 0.3)]
    assert fuse_teacher_boxes(cands, W) == []


def test_same_teacher_twice_counts_one_vote():
    cands = [TeacherBox("yoloe", (0, 0, 10, 10), 0.9),
             TeacherBox("yoloe", (1, 0, 11, 10), 0.8)]
    labels = fuse_teacher_boxes(cands, W)
    assert all(l.tier != "gold" for l in labels)
    assert all(l.votes == 1 for l in labels)


def test_far_apart_boxes_stay_separate():
    cands = [TeacherBox("yoloe", (0, 0, 10, 10), 0.9),
             TeacherBox("sam3", (200, 200, 210, 210), 0.9)]
    labels = fuse_teacher_boxes(cands, W)
    assert len(labels) == 2
    assert all(l.tier != "gold" for l in labels)


def test_zero_weight_teacher_ignored():
    cands = [TeacherBox("yoloe", (0, 0, 10, 10), 0.9),
             TeacherBox("sam3", (0, 0, 10, 10), 0.9)]
    labels = fuse_teacher_boxes(cands, {"yoloe": 1.0, "sam3": 0.0})
    assert all("sam3" not in l.teachers for l in labels)
    assert all(l.tier != "gold" for l in labels)


def test_fused_box_is_weighted_average():
    # Weighted by (teacher weight x score): 0.9 for yoloe, 0.3 for sam3.
    cands = [TeacherBox("yoloe", (0, 0, 10, 10), 0.9),
             TeacherBox("sam3", (2, 0, 12, 10), 0.3)]
    labels = fuse_teacher_boxes(cands, W)
    assert len(labels) == 1
    x1, y1, x2, y2 = labels[0].box
    assert x1 == pytest.approx(0.5, abs=1e-6)
    assert x2 == pytest.approx(10.5, abs=1e-6)
    assert y1 == pytest.approx(0.0, abs=1e-6)
    assert y2 == pytest.approx(10.0, abs=1e-6)


def test_empty_input():
    assert fuse_teacher_boxes([], W) == []
