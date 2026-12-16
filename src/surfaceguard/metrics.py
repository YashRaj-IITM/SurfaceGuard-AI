"""Competition-style score and per-class post-processing search (notebook section 6).

Score per image-defect pair set: S = 0.70 * foreground Dice + 0.20 * false-positive area score
+ 0.10 * empty-mask accuracy. The exact official false-positive formula was not supplied, so this is
a local proxy, not the Kaggle evaluator.

Arrays follow the notebook's ``predict_stats`` layout:
    I, P : (n_thresholds, n_images, n_classes) intersection and predicted area per threshold
    G    : (n_images, n_classes) ground-truth area
    CP   : (n_images, n_classes) presence-head probability
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

THRS = np.array([0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
                 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90])
MIN_AREAS = [1, 10, 25, 50, 100, 200, 400, 800, 1600, 3200]
CLS_THRS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

Params = Dict[str, Dict[str, float]]


def score_from_stats(inter, parea, garea, keep, canvas: int):
    gt_pos = garea > 0
    pa, it = np.where(keep, parea, 0), np.where(keep, inter, 0)
    dice = np.where(gt_pos, 2 * it / np.maximum(pa + garea, 1), 0.0)
    fg = dice[gt_pos].mean() if gt_pos.any() else 1.0
    neg = ~gt_pos
    fps = 1 - (pa[neg] / canvas).mean() if neg.any() else 1.0
    emp = (pa[neg] == 0).mean() if neg.any() else 1.0
    return 0.7 * fg + 0.2 * fps + 0.1 * emp, fg, fps, emp


def _param(t, ma, ct):
    return dict(thr=float(t), min_area=int(ma), cls_thr=float(ct))


def tune_per_class(I, P, G, CP, defects: Sequence[str], canvas: int) -> Params:
    """Maximise each class's own score."""
    params = {}
    for c, d in enumerate(defects):
        best = (-np.inf, None)
        for ti, t in enumerate(THRS):
            for ma in MIN_AREAS:
                for ct in CLS_THRS:
                    keep = (P[ti, :, c] >= ma) & (CP[:, c] >= ct)
                    s = score_from_stats(I[ti, :, c], P[ti, :, c], G[:, c], keep, canvas)[0]
                    if s > best[0]:
                        best = (s, _param(t, ma, ct))
        params[d] = best[1]
    return params


def tune_pooled(I, P, G, CP, defects: Sequence[str], canvas: int) -> Params:
    """Maximise each class's additive contribution to the score pooled over all pairs."""
    n_pos, n_neg = max(int((G > 0).sum()), 1), max(int((G == 0).sum()), 1)
    params = {}
    for c, d in enumerate(defects):
        pos, neg = G[:, c] > 0, G[:, c] == 0
        best = (-np.inf, None)
        for ti, t in enumerate(THRS):
            pa, it = P[ti, :, c], I[ti, :, c]
            dice = 2 * it / np.maximum(pa + G[:, c], 1)
            for ma in MIN_AREAS:
                for ct in CLS_THRS:
                    keep = (pa >= ma) & (CP[:, c] >= ct)
                    gain = (0.7 * dice[pos & keep].sum() / n_pos
                            - 0.2 * pa[neg & keep].sum() / (n_neg * canvas)
                            - 0.1 * (neg & keep).sum() / n_neg)
                    if gain > best[0]:
                        best = (gain, _param(t, ma, ct))
        params[d] = best[1]
    return params


def apply_params(params: Params, I, P, CP, defects: Sequence[str]):
    N, C = CP.shape
    inter, parea = np.zeros((N, C)), np.zeros((N, C))
    for c, d in enumerate(defects):
        p = params[d]
        ti = int(np.argmin(np.abs(THRS - p["thr"])))
        keep = (P[ti, :, c] >= p["min_area"]) & (CP[:, c] >= p["cls_thr"])
        inter[:, c], parea[:, c] = np.where(keep, I[ti, :, c], 0), np.where(keep, P[ti, :, c], 0)
    return inter, parea


def overall_score(params: Params, I, P, G, CP, defects: Sequence[str], canvas: int):
    inter, parea = apply_params(params, I, P, CP, defects)
    return score_from_stats(inter, parea, G, np.ones_like(G, bool), canvas)


def tune(I, P, G, CP, defects: Sequence[str], canvas: int) -> Tuple[Params, float, str]:
    """Return (params, pooled score, objective name) for the better of the two objectives."""
    cands = {"per_class": tune_per_class(I, P, G, CP, defects, canvas),
             "pooled": tune_pooled(I, P, G, CP, defects, canvas)}
    scores = {k: overall_score(v, I, P, G, CP, defects, canvas)[0] for k, v in cands.items()}
    best = max(scores, key=scores.get)
    return cands[best], float(scores[best]), best


def common_metrics(params: Params, I, P, G, CP, defects: Sequence[str], canvas: int) -> dict:
    it, pa = apply_params(params, I, P, CP, defects)
    score, fg, fps, emp = score_from_stats(it, pa, G, np.ones_like(G, bool), canvas)
    tp, fp, fn = it.sum(0), (pa - it).sum(0), (G - it).sum(0)
    pix_f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    pred, true = pa > 0, G > 0
    a, b, c_ = (pred & true).sum(0), (pred & ~true).sum(0), (~pred & true).sum(0)
    out = dict(score=float(score), fg_dice=float(fg), fp_score=float(fps), empty_acc=float(emp),
               pixel_accuracy=float(1 - (fp + fn).sum() / (G.size * canvas)),
               macro_pixel_f1=float(pix_f1.mean()),
               macro_presence_f1=float((2 * a / np.maximum(2 * a + b + c_, 1)).mean()),
               presence_accuracy=float((pred == true).mean()))
    for k, d in enumerate(defects):
        out[f"pixel_f1_{d}"] = float(pix_f1[k])
        out[f"presence_recall_{d}"] = float(a[k] / max(true[:, k].sum(), 1))
    return out


def sweep_table(I, P, G, canvas: int, taus=(0.3, 0.5, 0.7, 0.9)) -> pd.DataFrame:
    """Score with a single global pixel threshold and no area / presence gates."""
    rows = []
    for t in taus:
        ti = int(np.argmin(np.abs(THRS - t)))
        s, fg, fps, emp = score_from_stats(I[ti], P[ti], G, np.ones_like(G, bool), canvas)
        rows.append(dict(tau=t, fg_dice=fg, fp_score=fps, empty_acc=emp, score=s))
    return pd.DataFrame(rows).round(4)
