# K2: per-track hysteresis (t_high / t_low, link window, gap fill).
# Tests: .\.venv\Scripts\python.exe -m pytest tests\test_hysteresis.py -q

def tag_visible_per_frame(frames: list[int], scores: list[float],
                          t_high: float = 0.5, t_low: float = 0.25,
                          link_window: int = 5, max_gap: int = 3) -> dict[int, bool]:
    """For ONE tracked person.
    frames: frame numbers where this person was seen, ascending (may skip numbers).
    scores: the student's tag score for each of those frames (0.0 = no tag found).
    Returns {frame: True/False} for every input frame.
    Raises ValueError if len(frames) != len(scores)."""

    if len(frames) != len(scores):
        raise ValueError("Frames and scores must be the same length")
    if not frames:
        return {}

    confirmed = [f for f, s in zip(frames, scores) if s >= t_high]
    result: dict[int, bool] = {}
    for f, s in zip(frames, scores):
        if s >= t_high:
            result[f] = True
        elif s >= t_low and any(abs(f - c) <= link_window for c in confirmed):
            result[f] = True
        else:
            result[f] = False

    visible = [f for f in frames if result[f]]
    for prev, nxt in zip(visible, visible[1:]):
        gap = nxt - prev - 1
        if 0 < gap <= max_gap:
            for f in frames:
                if prev < f < nxt:
                    result[f] = True

    return result
