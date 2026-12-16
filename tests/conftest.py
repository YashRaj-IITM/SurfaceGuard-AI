"""Shared fixtures: a tiny synthetic dataset laid out like the competition data (no real data needed)."""
import cv2
import numpy as np
import pandas as pd
import pytest

from surfaceguard.rle import rle_encode

H, W = 128, 800
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]


def make_dataset(root, n_train=40, n_test=6, seed=0):
    """Write train/ and test/ JPEGs, train.csv and sample_submission.csv under ``root``."""
    rng = np.random.default_rng(seed)
    (root / "train").mkdir(parents=True)
    (root / "test").mkdir()
    rows = []
    for i in range(n_train):
        iid = f"tr{i:03d}"
        img = (rng.random((H, W)) * 60 + 80).astype(np.uint8)
        d = DEFECTS[i % 4] if i % 5 else None
        if d:
            m = np.zeros((H, W), np.uint8)
            x = int(rng.integers(0, W - 80))
            m[30:90, x:x + 80] = 1
            img[m == 1] = 230
            rows.append((iid, d, rle_encode(m)))
        rows += [(iid, dd, "") for dd in DEFECTS if dd != d]
        cv2.imwrite(str(root / "train" / f"{iid}.jpg"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    pd.DataFrame(rows, columns=["image_id", "defect_type", "mask_rle"]).to_csv(root / "train.csv", index=False)
    sub = []
    for j in range(n_test):
        tid = f"te{j:02d}"
        img = (rng.random((H, W)) * 255).astype(np.uint8)
        cv2.imwrite(str(root / "test" / f"{tid}.jpg"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        sub += [(f"{tid}_{d}", tid, d, "") for d in DEFECTS]
    pd.DataFrame(sub, columns=["ID", "image_id", "defect_type", "mask_rle"]).to_csv(
        root / "sample_submission.csv", index=False)
    return root


@pytest.fixture
def fake_dataset(tmp_path):
    return make_dataset(tmp_path / "data")
