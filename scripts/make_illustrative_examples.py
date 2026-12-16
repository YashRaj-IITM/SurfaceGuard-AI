"""Generate the illustrative example strips shown in the app (deployment/examples/).

The competition images may not be redistributed, so the app ships no real surface data. These
800 x 128 grayscale strips are procedurally generated from fixed random seeds: a streaked metal-like
texture, optionally with drawn synthetic marks. They are illustrations only. The model's output on
them is a genuine prediction, but it says nothing about performance on real surfaces.

    python scripts/make_illustrative_examples.py            # writes deployment/examples/*.png
"""
from pathlib import Path

import cv2
import numpy as np

H, W = 128, 800
OUT = Path(__file__).resolve().parents[1] / "deployment" / "examples"


def texture(seed):
    rng = np.random.default_rng(seed)
    streak = cv2.resize(rng.normal(0, 1, (H, 40)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    low = cv2.resize(rng.normal(0, 1, (4, 12)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0, 1, (H, W)).astype(np.float32)
    return 95 + 10 * streak + 12 * low + 6 * grain, rng


def plain():
    img, _ = texture(11)
    return img


def bright_scratches():
    img, rng = texture(13)
    for k in range(3):
        x0 = 120 + 220 * k
        pts = np.array([[x0 + rng.integers(-10, 10), 5], [x0 + 40 + rng.integers(-10, 10), 64], [x0 + 70, 123]], np.int32)
        cv2.polylines(img, [pts], False, 200, 3)
    return img


def dark_patch():
    img, rng = texture(12)
    yy, xx = np.mgrid[:H, :W]
    blob = np.zeros((H, W), np.float32)
    for _ in range(9):
        cx, cy, r = 330 + rng.integers(-40, 40), 64 + rng.integers(-25, 25), rng.integers(12, 26)
        blob = np.maximum(blob, np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2)))
    return img - 70 * (blob > 0.5) * (0.7 + 0.3 * rng.random((H, W)))


EXAMPLES = {
    "illustrative_1_plain_texture.png": plain,
    "illustrative_2_synthetic_bright_scratches.png": bright_scratches,
    "illustrative_3_synthetic_dark_patch.png": dark_patch,
}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in EXAMPLES.items():
        cv2.imwrite(str(OUT / name), np.clip(make(), 0, 255).astype(np.uint8))
        print("wrote", OUT / name)
