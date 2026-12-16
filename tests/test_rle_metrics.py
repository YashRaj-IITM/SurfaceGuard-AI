"""Unit tests for RLE and the scoring / tuning code (numpy only; no GPU or dataset needed).

    PYTHONPATH=src python -m pytest -q tests
"""
import numpy as np
import pytest

from surfaceguard.metrics import THRS, apply_params, common_metrics, score_from_stats, tune
from surfaceguard.rle import detect_offset, rle_decode, rle_encode, validate_rle

H, W = 128, 800
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]


def test_rle_round_trip_random_masks():
    rng = np.random.RandomState(0)
    for _ in range(20):
        m = (rng.rand(H, W) > 0.97).astype(np.uint8)
        assert (rle_decode(rle_encode(m), H, W) == m).all()


def test_rle_column_major_one_based():
    # Example used in the notebooks: starts 3201/3329/3457 are exactly H apart -> adjacent columns.
    m = rle_decode("3201 12 3329 12 3457 12", H, W)
    assert m.sum() == 36
    assert set(np.unique(np.nonzero(m)[1])) == {25, 26, 27}
    assert set(np.unique(np.nonzero(m)[0])) == set(range(12))


def test_empty_mask_is_single_space():
    assert rle_encode(np.zeros((H, W), np.uint8)) == " "
    assert rle_decode(" ", H, W).sum() == 0


def test_detect_offset():
    assert detect_offset(["5 3", "10 2"]) == 1
    assert detect_offset(["0 3", "10 2"]) == 0


def test_validate_rle_rejects_bad_runs():
    validate_rle("1 5 10 3", H * W)
    with pytest.raises(AssertionError):
        validate_rle("1 5 3 3", H * W)       # overlapping runs
    with pytest.raises(AssertionError):
        validate_rle(f"{H * W} 2", H * W)    # past the canvas


def _perfect_stats(n=40, seed=1):
    """Stats for a predictor whose output equals ground truth at every threshold."""
    rng = np.random.RandomState(seed)
    G = (rng.rand(n, 4) > 0.6) * rng.randint(50, 5000, (n, 4))
    I = np.repeat(G[None], len(THRS), 0).astype(float)
    P = I.copy()
    CP = (G > 0).astype(float)
    return I, P, G, CP


def test_score_is_one_for_perfect_prediction():
    I, P, G, CP = _perfect_stats()
    s, fg, fps, emp = score_from_stats(I[0], P[0], G, np.ones_like(G, bool), H * W)
    assert s == pytest.approx(1.0) and fg == pytest.approx(1.0) and fps == 1.0 and emp == 1.0


def test_tune_recovers_perfect_score_and_metrics():
    I, P, G, CP = _perfect_stats()
    params, score, objective = tune(I, P, G, CP, DEFECTS, H * W)
    assert set(params) == set(DEFECTS) and objective in {"per_class", "pooled"}
    assert score == pytest.approx(1.0)
    met = common_metrics(params, I, P, G, CP, DEFECTS, H * W)
    assert met["macro_pixel_f1"] == pytest.approx(1.0) and met["presence_accuracy"] == 1.0


def test_presence_gate_removes_false_positives():
    I, P, G, CP = _perfect_stats()
    neg = G == 0
    P = P + neg[None] * 300          # spurious 300-px masks on negative pairs
    CP = np.where(neg, 0.1, 0.95)    # presence head says "absent" there
    params = {d: dict(thr=0.5, min_area=1, cls_thr=0.5) for d in DEFECTS}
    _, pa = apply_params(params, I, P, CP, DEFECTS)
    assert (pa[neg] == 0).all()
