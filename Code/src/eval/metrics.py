"""K3: metrics. Precision is the headline; recall sits next to it."""
from __future__ import annotations

import math


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def frame_metrics(pred: dict[int, bool], truth: dict[int, bool]) -> dict[str, float]:
    """Compare only frames present in BOTH dicts.
    Returns keys: tp, fp, fn, tn, precision, recall, f1, accuracy. Any 0/0 is defined as 0.0."""
    tp = fp = fn = tn = 0
    for f in pred.keys() & truth.keys():
        p, t = pred[f], truth[f]
        if p and t:
            tp += 1
        elif p and not t:
            fp += 1
        elif not p and t:
            fn += 1
        else:
            tn += 1
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    accuracy = _safe_div(tp + tn, tp + fp + fn + tn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "accuracy": accuracy}


def segments_from_flags(flags: dict[int, bool]) -> list[tuple[int, int]]:
    """Runs of consecutive True frames -> (start, end), inclusive, sorted. A missing frame ends a run."""
    runs: list[list[int]] = []
    for f in sorted(flags):
        if not flags[f]:
            continue
        if runs and f == runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return [(s, e) for s, e in runs]


def xy_error(pred_xy: dict[int, tuple[float, float]],
             true_xy: dict[int, tuple[float, float]],
             within_px: float = 30.0) -> dict[str, float]:
    """Euclidean pixel distance on frames present in both.
    Returns keys: n, mean, median, pct_within (0..100). With n == 0 the rest are NaN."""
    common = sorted(pred_xy.keys() & true_xy.keys())
    if not common:
        return {"n": 0, "mean": math.nan, "median": math.nan, "pct_within": math.nan}
    dists = sorted(math.hypot(pred_xy[f][0] - true_xy[f][0], pred_xy[f][1] - true_xy[f][1]) for f in common)
    n = len(dists)
    mean = sum(dists) / n
    mid = n // 2
    median = dists[mid] if n % 2 else (dists[mid - 1] + dists[mid]) / 2
    pct = 100.0 * sum(1 for d in dists if d <= within_px) / n
    return {"n": n, "mean": mean, "median": median, "pct_within": pct}
