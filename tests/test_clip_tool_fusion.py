"""Unit checks for clip_tool.fusion (no model / torch required)."""

import numpy as np
import pytest

from clip_tool.fusion import QueryResult, fuse, _expand_clamp


CLIP_LEN = 2.0


def test_global_offset_placement():
    # a moment predicted in a chunk that starts at 120s must land near 120s
    duration = 260.0
    n = int(duration / CLIP_LEN)
    sal = np.zeros(70)
    results = [
        QueryResult(
            query_id="funny", weight=1.0,
            windows=[(124.0, 130.0, 0.9)],
            saliency=sal, chunk_start=120.0,
        )
    ]
    clips, curve = fuse(results, duration, CLIP_LEN, 15, 60, top_k=5)
    assert clips, "expected at least one candidate"
    top = clips[0]
    # candidate should sit around the predicted moment, not at time 0
    assert 110.0 <= top.start <= 135.0
    assert len(curve) == pytest.approx(n, abs=1)


def test_short_moment_expands_toward_saliency():
    # 4s moment, saliency high on the left -> should grow left, reach >= min_clip
    duration = 100.0
    n = int(duration / CLIP_LEN)
    sal = np.zeros(n)
    sal[10:20] = 5.0  # 20s..40s region is very salient (left of the moment)
    results = [
        QueryResult("action", 1.0, windows=[(40.0, 44.0, 0.8)], saliency=sal, chunk_start=0.0)
    ]
    clips, _ = fuse(results, duration, CLIP_LEN, min_clip=15, max_clip=60, top_k=5)
    top = clips[0]
    assert top.duration >= 15.0
    # grew toward the salient left side
    assert top.start < 40.0


def test_long_window_shrinks_to_best_subwindow():
    duration = 200.0
    n = int(duration / CLIP_LEN)
    curve = np.zeros(n)
    # peak saliency around 150s..170s
    curve[75:85] = 10.0
    s, e = _expand_clamp(10.0, 180.0, curve, duration, CLIP_LEN, 15, 60)
    assert (e - s) <= 60.0 + 1e-6
    # the retained window should overlap the salient region
    assert s <= 170.0 and e >= 150.0


def test_clamped_at_video_edges():
    duration = 30.0
    n = int(duration / CLIP_LEN)
    sal = np.ones(n)
    results = [
        QueryResult("funny", 1.0, windows=[(26.0, 29.0, 0.7)], saliency=sal, chunk_start=0.0)
    ]
    clips, _ = fuse(results, duration, CLIP_LEN, 15, 60, top_k=5)
    top = clips[0]
    assert top.start >= 0.0
    assert top.end <= duration + 1e-6


def test_nms_collapses_duplicates():
    # two queries fire on essentially the same region -> one clip after NMS
    duration = 120.0
    n = int(duration / CLIP_LEN)
    sal_a = np.zeros(n); sal_a[25:35] = 4.0
    sal_b = np.zeros(n); sal_b[25:35] = 4.0
    results = [
        QueryResult("funny", 1.0, windows=[(50.0, 62.0, 0.9)], saliency=sal_a, chunk_start=0.0),
        QueryResult("hype", 1.0, windows=[(51.0, 63.0, 0.85)], saliency=sal_b, chunk_start=0.0),
    ]
    clips, _ = fuse(results, duration, CLIP_LEN, 15, 60, top_k=5, iou_threshold=0.30)
    # both moments overlap heavily -> should collapse to a single clip
    assert len(clips) == 1


def test_empty_results():
    clips, curve = fuse([], 100.0, CLIP_LEN, 15, 60, top_k=5)
    assert clips == []
    assert len(curve) == 50
