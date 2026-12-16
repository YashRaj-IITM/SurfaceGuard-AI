"""Run-length encoding used by the competition: column-major order, 1-based starts.

An absent mask is written as a single space, as in the notebook submissions.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def detect_offset(rles: Iterable[str]) -> int:
    """Return 0 if any run starts at pixel 0, otherwise 1 (the notebook's RLE_OFFSET check)."""
    starts = np.concatenate([np.array(r.split()[0::2], dtype=np.int64) for r in rles if r and r.strip()])
    return 0 if starts.min() == 0 else 1


def rle_decode(rle: str, h: int, w: int, offset: int = 1) -> np.ndarray:
    m = np.zeros(h * w, np.uint8)
    if rle and rle.strip():
        s = np.array(rle.split(), dtype=np.int64)
        for st, ln in zip(s[0::2], s[1::2]):
            m[st - offset: st - offset + ln] = 1
    return m.reshape((h, w), order="F")


def rle_encode(mask: np.ndarray, offset: int = 1) -> str:
    p = np.concatenate([[0], np.asarray(mask, np.uint8).flatten(order="F"), [0]])
    runs = np.where(p[1:] != p[:-1])[0] + offset
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs)) if len(runs) else " "


def validate_rle(rle: str, canvas: int) -> None:
    """Assert the checks applied to every non-empty row before a submission is saved."""
    r = np.array(rle.split(), dtype=np.int64)
    assert len(r) % 2 == 0, "odd number of RLE values"
    st, ln = r[0::2], r[1::2]
    assert (st >= 1).all() and (ln > 0).all() and (st + ln - 1 <= canvas).all(), "run outside canvas"
    assert (st[1:] > st[:-1] + ln[:-1] - 1).all(), "runs overlap or are unsorted"
