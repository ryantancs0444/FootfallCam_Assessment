"""Per-video data folders (src/datapaths.py)."""
import argparse

import pytest

from src.datapaths import REPO, add_video_name_arg, data_dir, labels_runs_dir, teachers_dir


def test_no_name_keeps_original_layout():
    assert data_dir() == REPO / "data"
    assert teachers_dir() == REPO / "runs" / "teachers"
    assert labels_runs_dir() == REPO / "runs" / "labels"


def test_named_video_gets_its_own_folders():
    assert data_dir("cam2") == REPO / "data" / "videos" / "cam2"
    assert teachers_dir("cam2") == REPO / "runs" / "teachers" / "cam2"
    assert labels_runs_dir("cam2") == REPO / "runs" / "labels" / "cam2"


@pytest.mark.parametrize("bad", ["../x", "a b", "a/b", ""])
def test_video_name_rejects_unsafe_names(bad):
    ap = argparse.ArgumentParser()
    add_video_name_arg(ap)
    with pytest.raises(SystemExit):
        ap.parse_args(["--video-name", bad])


def test_video_name_defaults_to_none():
    ap = argparse.ArgumentParser()
    add_video_name_arg(ap)
    assert ap.parse_args([]).video_name is None
