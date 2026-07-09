"""Score fusion for the Shorts Finder pipeline.

Pure Python / NumPy (no torch) so it can be unit-tested without a model.

Given per-(chunk, query) predictions from the Lighthouse model, this module:
  * stitches per-chunk saliency into a single global saliency curve per query,
  * normalizes each query's curve (the raw saliency logits are only comparable
    *within* one query),
  * fuses the curves into one weighted "virality" curve,
  * expands/clamps every candidate moment to the requested clip length,
  * scores candidates and de-duplicates overlapping ones with temporal NMS.
"""

from dataclasses import dataclass, field
from math import ceil, floor
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class QueryResult:
    """One (chunk, query) prediction, timestamps already offset to global time."""
    query_id: str
    weight: float
    # each window: (global_start_s, global_end_s, score in [0, 1])
    windows: List[Tuple[float, float, float]]
    # raw per-clip saliency logits for this chunk (length ~= chunk_len / clip_len)
    saliency: np.ndarray
    chunk_start: float  # seconds, where this chunk begins in the full video


@dataclass
class ClipCandidate:
    start: float
    end: float
    score: float
    # [(query_id, contribution in [0, 1]), ...] sorted desc, for the UI table
    top_queries: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _global_saliency_per_query(
    results: List[QueryResult],
    n_bins: int,
    clip_len: float,
) -> Dict[str, np.ndarray]:
    """Stitch per-chunk saliency into one normalized [0,1] curve per query."""
    sums: Dict[str, np.ndarray] = {}
    counts: Dict[str, np.ndarray] = {}

    for r in results:
        if r.query_id not in sums:
            sums[r.query_id] = np.zeros(n_bins, dtype=np.float64)
            counts[r.query_id] = np.zeros(n_bins, dtype=np.float64)
        sal = np.asarray(r.saliency, dtype=np.float64).ravel()
        offset = int(round(r.chunk_start / clip_len))
        for i, val in enumerate(sal):
            b = offset + i
            if 0 <= b < n_bins:
                sums[r.query_id][b] += val
                counts[r.query_id][b] += 1.0

    curves: Dict[str, np.ndarray] = {}
    for qid, s in sums.items():
        c = counts[qid]
        # mean where covered by >=1 chunk; NaN elsewhere
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(c > 0, s / np.maximum(c, 1e-9), np.nan)
        if np.all(np.isnan(mean)):
            curves[qid] = np.zeros(n_bins)
            continue
        # fill gaps with the query's own minimum before normalizing
        fill = np.nanmin(mean)
        mean = np.where(np.isnan(mean), fill, mean)
        curves[qid] = _minmax(mean)
    return curves


def _combined_curve(
    curves: Dict[str, np.ndarray],
    weights: Dict[str, float],
    n_bins: int,
) -> np.ndarray:
    total_w = sum(weights.get(q, 1.0) for q in curves) or 1.0
    combined = np.zeros(n_bins, dtype=np.float64)
    for qid, curve in curves.items():
        combined += weights.get(qid, 1.0) * curve
    return combined / total_w


def _bin_index(t: float, clip_len: float, n_bins: int) -> int:
    return int(min(max(t / clip_len, 0), n_bins - 1))


def _window_mean(s: float, e: float, curve: np.ndarray, clip_len: float) -> float:
    n_bins = len(curve)
    b0 = _bin_index(s, clip_len, n_bins)
    b1 = _bin_index(max(e - 1e-6, s), clip_len, n_bins)
    return float(np.mean(curve[b0:b1 + 1]))


def _expand_clamp(
    s: float,
    e: float,
    curve: np.ndarray,
    duration: float,
    clip_len: float,
    min_clip: float,
    max_clip: float,
) -> Tuple[float, float]:
    """Grow a too-short window towards higher saliency; shrink a too-long one."""
    s = max(0.0, min(s, duration))
    e = max(s, min(e, duration))
    n_bins = len(curve)

    # too short -> grow one clip_len step at a time toward the more salient side
    guard = 0
    while (e - s) < min_clip and (s > 0.0 or e < duration) and guard < 10_000:
        guard += 1
        can_left, can_right = s > 0.0, e < duration
        left_val = curve[_bin_index(s - clip_len, clip_len, n_bins)] if can_left else -np.inf
        right_val = curve[_bin_index(e + clip_len, clip_len, n_bins)] if can_right else -np.inf
        if can_left and (left_val >= right_val or not can_right):
            s = max(0.0, s - clip_len)
        elif can_right:
            e = min(duration, e + clip_len)
        else:
            break

    # too long -> slide a max_clip window inside (s, e), keep the highest-sum spot
    if (e - s) > max_clip:
        best_start, best_sum = s, -np.inf
        step = clip_len
        pos = s
        while pos <= e - max_clip + 1e-6:
            b0 = _bin_index(pos, clip_len, n_bins)
            b1 = _bin_index(pos + max_clip - 1e-6, clip_len, n_bins)
            ssum = float(np.sum(curve[b0:b1 + 1]))
            if ssum > best_sum:
                best_sum, best_start = ssum, pos
            pos += step
        s, e = best_start, best_start + max_clip

    # snap to whole seconds with a small lead-in
    s = max(0.0, floor(s) - 0.5)
    e = min(duration, float(ceil(e)))
    if e - s > max_clip:
        e = s + max_clip
    return s, e


def _iou(a: ClipCandidate, b: ClipCandidate) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = (a.end - a.start) + (b.end - b.start) - inter
    return inter / union if union > 0 else 0.0


def fuse(
    results: List[QueryResult],
    duration: float,
    clip_len: float,
    min_clip: float,
    max_clip: float,
    top_k: int,
    iou_threshold: float = 0.30,
) -> Tuple[List[ClipCandidate], np.ndarray]:
    """Fuse per-query predictions into a ranked list of clip candidates.

    Returns (ranked candidates, fused global saliency curve).
    """
    n_bins = max(1, int(ceil(duration / clip_len)))

    weights: Dict[str, float] = {}
    for r in results:
        weights[r.query_id] = r.weight

    curves = _global_saliency_per_query(results, n_bins, clip_len)
    combined = _combined_curve(curves, weights, n_bins) if curves else np.zeros(n_bins)

    # candidate pool: every predicted window, weighted by its query
    raw_candidates: List[Tuple[float, float, float]] = []  # (s, e, raw)
    for r in results:
        for (ws, we, score) in r.windows:
            s = max(0.0, min(ws, duration))
            e = max(s, min(we, duration))
            if e - s < 1e-3:
                continue
            raw_candidates.append((s, e, r.weight * float(score)))

    if not raw_candidates:
        return [], combined

    raws = np.array([c[2] for c in raw_candidates], dtype=np.float64)
    raw_norm = _minmax(raws)

    candidates: List[ClipCandidate] = []
    for (s, e, _raw), rn in zip(raw_candidates, raw_norm):
        es, ee = _expand_clamp(s, e, combined, duration, clip_len, min_clip, max_clip)
        sal_mean = _window_mean(es, ee, combined, clip_len)
        score = 0.5 * float(rn) + 0.5 * sal_mean
        top_queries = _explain(es, ee, curves, weights, clip_len)
        candidates.append(ClipCandidate(es, ee, score, top_queries))

    candidates.sort(key=lambda c: c.score, reverse=True)

    # temporal NMS: collapses near-duplicates from different queries/chunks
    selected: List[ClipCandidate] = []
    for cand in candidates:
        if all(_iou(cand, kept) < iou_threshold for kept in selected):
            selected.append(cand)
        if len(selected) >= top_k:
            break

    return selected, combined


def _explain(
    s: float,
    e: float,
    curves: Dict[str, np.ndarray],
    weights: Dict[str, float],
    clip_len: float,
    top_n: int = 3,
) -> List[Tuple[str, float]]:
    """Which queries are most active over [s, e] — the 'why' for the UI."""
    contribs: List[Tuple[str, float]] = []
    for qid, curve in curves.items():
        contribs.append((qid, _window_mean(s, e, curve, clip_len)))
    contribs.sort(key=lambda x: x[1], reverse=True)
    return contribs[:top_n]
