"""Data discovery, preprocessing, datasets and the shared splits (notebook sections 2 and 5)."""
from __future__ import annotations

import glob
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import Dataset

from .rle import detect_offset, rle_decode

GRAY_MEAN, GRAY_STD = np.float32(0.449), np.float32(0.226)
RGB_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class DataInfo:
    train_imgs: Dict[str, str]
    test_imgs: Dict[str, str]
    train_ids: List[str]
    sub: pd.DataFrame
    rle_map: Dict[Tuple[str, str], str]
    defects: List[str]
    h: int
    w: int
    is_gray: bool
    rle_offset: int

    @property
    def canvas(self) -> int:
        return self.h * self.w

    def presence(self, ids: Sequence[str] | None = None) -> np.ndarray:
        ids = self.train_ids if ids is None else ids
        return np.array([[(i, d) in self.rle_map for d in self.defects] for i in ids], dtype=int)


def _find_one(root: str, name: str) -> str:
    hits = glob.glob(f"{root}/**/{name}", recursive=True)
    assert hits, f"{name} not found under {root}"
    return hits[0]


def _index_images(root: str, folder: str) -> Dict[str, str]:
    paths = glob.glob(f"{root}/**/{folder}/*.jpg", recursive=True)
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}


def discover(input_root: str) -> DataInfo:
    """Locate the competition files, detect image size / colour mode / RLE offset, check the submission format."""
    train_imgs, test_imgs = _index_images(input_root, "train"), _index_images(input_root, "test")
    tr = pd.read_csv(_find_one(input_root, "train.csv"))
    sub = pd.read_csv(_find_one(input_root, "sample_submission.csv"))
    tr["mask_rle"] = tr["mask_rle"].fillna("").astype(str).str.strip()
    defects = sorted(sub["defect_type"].unique())
    rle_map = {(r.image_id, r.defect_type): r.mask_rle for r in tr.itertuples() if r.mask_rle}
    train_ids = sorted(train_imgs)

    shapes, grays = [], []
    for p in [train_imgs[i] for i in train_ids[:64]]:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        shapes.append(im.shape[:2])
        grays.append(max(np.abs(im[..., 0].astype(int) - im[..., 1]).max(),
                         np.abs(im[..., 0].astype(int) - im[..., 2]).max()) <= 3)
    h, w = max(set(shapes), key=shapes.count)

    assert list(sub.columns) == ["ID", "image_id", "defect_type", "mask_rle"]
    assert not sub.duplicated(["image_id", "defect_type"]).any() and set(sub.image_id) == set(test_imgs)
    return DataInfo(train_imgs, test_imgs, train_ids, sub, rle_map, defects, h, w, all(grays),
                    detect_offset(rle_map.values()))


def read_img(path: str, is_gray: bool) -> np.ndarray:
    if is_gray:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)[..., None]
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def to_tensor(im: np.ndarray, is_gray: bool) -> torch.Tensor:
    mean, std = (GRAY_MEAN, GRAY_STD) if is_gray else (RGB_MEAN, RGB_STD)
    x = (im.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def augment(img: np.ndarray, mask: np.ndarray, crop_w: int):
    """Training augmentation: random crop, flips, brightness/contrast, Gaussian noise, blur."""
    w = img.shape[1]
    cw = min(crop_w, w)
    x0 = random.randint(0, w - cw)
    img, mask = img[:, x0:x0 + cw], mask[:, x0:x0 + cw]
    if random.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if random.random() < 0.5:
        img, mask = img[::-1], mask[::-1]
    img = np.ascontiguousarray(img)
    if random.random() < 0.4:
        img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20), 0, 255)
    if random.random() < 0.2:
        img = np.clip(img.astype(np.float32) + np.random.randn(*img.shape).astype(np.float32) * random.uniform(2, 8), 0, 255)
    if random.random() < 0.15:
        img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0).reshape(img.shape)
    return img, mask


class SegDS(Dataset):
    """Returns (image tensor, 4-channel mask, 4 presence labels)."""

    def __init__(self, info: DataInfo, ids: Sequence[str], train: bool, crop_w: int = 800):
        self.info, self.ids, self.train, self.crop_w = info, list(ids), train, crop_w

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        info, iid = self.info, self.ids[i]
        img = read_img(info.train_imgs[iid], info.is_gray)
        h, w = img.shape[:2]
        mask = np.stack([rle_decode(info.rle_map.get((iid, d), ""), h, w, info.rle_offset) for d in info.defects], -1)
        if self.train:
            img, mask = augment(img, mask, self.crop_w)
        m = torch.from_numpy(np.ascontiguousarray(mask.transpose(2, 0, 1)).astype(np.float32))
        return to_tensor(img, info.is_gray), m, (m.flatten(1).amax(1) > 0).float()


class TestDS(Dataset):
    def __init__(self, info: DataInfo, ids: Sequence[str]):
        self.info, self.ids = info, list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return to_tensor(read_img(self.info.test_imgs[self.ids[i]], self.info.is_gray), self.info.is_gray), i


def worker_init(_):
    np.random.seed(torch.initial_seed() % 2**32)


@dataclass
class Splits:
    folds: list          # list of (train_idx, valid_idx) into info.train_ids
    cal_pos: np.ndarray  # positions inside fold-0 validation used for calibration
    hold_pos: np.ndarray  # positions inside fold-0 validation used for the holdout comparison


def make_splits(info: DataInfo, n_folds: int = 5, seed: int = 42) -> Splits:
    """Stratified folds on the defect-presence pattern; fold-0 validation split into calibration / holdout halves."""
    ids, presence = info.train_ids, info.presence()
    combo = ["".join(str(int((i, d) in info.rle_map)) for d in info.defects) for i in ids]
    vc = pd.Series(combo).value_counts()
    combo = [c if vc[c] >= n_folds else "rare" for c in combo]
    folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(ids, combo))
    va0 = folds[0][1]
    cal_pos, hold_pos = train_test_split(np.arange(len(va0)), test_size=0.5, random_state=seed,
                                         stratify=presence[va0].any(1).astype(int))
    return Splits(folds, np.sort(cal_pos), np.sort(hold_pos))


def sample_weights(info: DataInfo, ids: Sequence[str]) -> List[float]:
    """Weight = 1 + sum of inverse-sqrt class frequencies of the defects present in the image."""
    inv = 1 / np.sqrt(info.presence().mean(0) + 1e-6)
    inv = inv / inv.mean()
    return [1.0 + sum(inv[c] for c, d in enumerate(info.defects) if (i, d) in info.rle_map) for i in ids]
