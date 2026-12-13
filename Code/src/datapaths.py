"""Where each video's labelling data lives, so several videos can be labelled side by side.

No video name: the original single-video layout (data/..., runs/teachers/...), kept so the
sample video's outputs do not move. With a name: data/videos/<name>/... and runs/teachers/<name>/...
The PDF exemplars (data/exemplars) are shared by every video.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def data_dir(video_name: str | None = None) -> Path:
    """tracks.csv, crops/, crops_png/, anchors/ and labels/ of one video."""
    return REPO / "data" if not video_name else REPO / "data" / "videos" / video_name


def teachers_dir(video_name: str | None = None) -> Path:
    """yoloe.csv, sam3.csv and teacher_top.csv of one video."""
    return REPO / "runs" / "teachers" if not video_name else REPO / "runs" / "teachers" / video_name


def labels_runs_dir(video_name: str | None = None) -> Path:
    """Label stats and grids of one video."""
    return REPO / "runs" / "labels" if not video_name else REPO / "runs" / "labels" / video_name


def video_name_type(s: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", s):
        raise argparse.ArgumentTypeError("use letters, digits, _ and - only")
    return s


def add_video_name_arg(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--video-name", type=video_name_type, default=None,
                    help="label this video under data/videos/<name>/ (default: the original data/ layout)")
