# K1: consensus voting between the teacher boxes.
# Tests: .\.venv\Scripts\python.exe -m pytest tests\test_consensus.py -q

from dataclasses import dataclass

Box = tuple[float, float, float, float]   # (x1, y1, x2, y2), pixels, x2 > x1 and y2 > y1

@dataclass
class TeacherBox:
    teacher: str      # "yoloe" or "sam3" (the two teachers kept after P2)
    box: Box
    score: float      # that teacher's confidence, 0..1

@dataclass
class PseudoLabel:
    box: Box          # fused box
    score: float      # fused confidence, 0..1
    votes: int        # number of DIFFERENT teachers in agreement
    teachers: list[str]
    tier: str         # "gold" or "silver"


def iou(a: Box, b: Box) -> float:
    """Intersection-over-union of two boxes. 0.0 when they don't overlap
    (touching edges count as no overlap). Never divides by zero."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    left    = max(ax1, bx1)
    top     = max(ay1, by1)
    right   = min(ax2, bx2)
    bottom  = min(ay2, by2)
    width   = right-left
    height  = bottom-top
    if width <= 0 or height <=0:
        return 0.0
    inter   = width*height
    area_a  = (ax2-ax1)*(ay2-ay1)
    area_b  = (bx2-bx1)*(by2-by1)
    union   = area_a+area_b-inter
    if union <=0:
        return 0.0
    return inter/union

def fuse_teacher_boxes(cands: list[TeacherBox], weights: dict[str, float],
                       iou_thr: float = 0.3, gold_votes: int = 2,
                       silver_score: float = 0.6) -> list[PseudoLabel]:
    """Group agreeing boxes from different teachers into pseudo-labels."""
    labels = []    
    kept = [c for c in cands if weights.get(c.teacher, 0.0)>0] 
    if not kept:
        return []
    ranked = sorted(kept, key=lambda c: weights[c.teacher]*c.score)
    groups: list[list[TeacherBox]] = []
    for c in ranked:
        placed = False
        for g in groups:
            fits = (iou(g[0].box, c.box) >= iou_thr
                and all(m.teacher != c.teacher for m in g))
            if fits:
                g.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])
    for g in groups:
        votes = len({m.teacher for m in g})                  
        wb = [weights[m.teacher] * m.score for m in g]       
        total_wb = sum(wb)
        box = tuple(sum(w * m.box[i] for w, m in zip(wb, g)) / total_wb
    for i in range(4))                       
        ws = [weights[m.teacher] for m in g]                
        score = sum(w * m.score for w, m in zip(ws, g)) / sum(ws)
        if votes >= gold_votes:
            tier = "gold"                                    
        elif score >= silver_score:
            tier = "silver"                                  
        else:
            continue                                         
        labels.append(PseudoLabel(
        box=box,                                        
        score=score,
        votes=votes,
        teachers=[m.teacher for m in g],                
        tier=tier,))

    labels.sort(key=lambda l: l.score, reverse=True)         
    return labels