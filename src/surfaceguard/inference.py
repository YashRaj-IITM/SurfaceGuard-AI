"""Inference: 4-view flip TTA, fold ensembling, post-processing and submission writing (notebook section 9).

CLI (test set -> submission.csv):
    python -m surfaceguard.inference --input-root /path/to/competition --work-dir outputs \
        --models unet_r34_fold0 unet_r34_fold1
expects ``<work-dir>/<model>.pt`` and ``<work-dir>/params.json`` produced by ``surfaceguard.train``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import THRS
from .models import load_checkpoint, net_forward
from .rle import rle_encode
from .validation import validate_submission


@torch.no_grad()
def ens_forward(models: Sequence[torch.nn.Module], x: torch.Tensor, tta: bool):
    """Average sigmoid masks / presence over models and (optionally) the 4 flip views."""
    flips = [None] + ([[3], [2], [2, 3]] if tta else [])
    seg_sum, cls_sum, n = 0, 0, 0
    with torch.autocast(device_type="cuda", enabled=x.is_cuda):
        for mdl in models:
            for dims in flips:
                s, c = net_forward(mdl, x if dims is None else x.flip(dims))
                s, c = s.float().sigmoid(), c.float().sigmoid()
                seg_sum = seg_sum + (s if dims is None else s.flip(dims))
                cls_sum = cls_sum + c
                n += 1
    return seg_sum / n, cls_sum / n


@torch.no_grad()
def predict_stats(models, loader, device, tta=False):
    """Per image and class, for every threshold in THRS: intersection I and predicted area P; true area G; presence CP."""
    for m in models:
        m.eval()
    I, P, G, CP = [], [], [], []
    for x, m, _ in loader:
        x, m = x.to(device), m.to(device) > 0.5
        seg, cls = ens_forward(models, x, tta)
        ib, pb = [], []
        for t in THRS:
            b = seg > float(t)
            ib.append((b & m).sum((2, 3)))
            pb.append(b.sum((2, 3)))
        I.append(torch.stack(ib).cpu())
        P.append(torch.stack(pb).cpu())
        G.append(m.sum((2, 3)).cpu())
        CP.append(cls.cpu())
    return (torch.cat(I, 1).numpy(), torch.cat(P, 1).numpy(), torch.cat(G, 0).numpy(), torch.cat(CP, 0).numpy())


def postprocess(seg: np.ndarray, cls: np.ndarray, params: Dict, defects: Sequence[str]) -> Dict[str, np.ndarray]:
    """Apply per-class pixel threshold, presence gate and minimum area to one image. Returns kept masks."""
    out = {}
    for c, d in enumerate(defects):
        p = params[d]
        m = seg[c] > p["thr"]
        if cls[c] >= p["cls_thr"] and m.sum() >= p["min_area"]:
            out[d] = m
    return out


@torch.no_grad()
def predict_test(models, dataset, ids: List[str], params, defects, device, tta=True, batch_size=16,
                 num_workers=4, rle_offset=1):
    dl = DataLoader(dataset, batch_size, shuffle=False, num_workers=num_workers)
    out = {}
    for x, idxs in tqdm(dl, desc="test inference"):
        seg, cls = ens_forward(models, x.to(device), tta)
        seg, cls = seg.cpu().numpy(), cls.cpu().numpy()
        for b in range(x.shape[0]):
            iid = ids[int(idxs[b])]
            kept = postprocess(seg[b], cls[b], params, defects)
            for d in defects:
                out[(iid, d)] = rle_encode(kept[d], rle_offset) if d in kept else " "
    return out


def save_submission(df: pd.DataFrame, sample: pd.DataFrame, filename: str, canvas: int) -> str:
    """Validate format and every RLE, write atomically, re-read to confirm; return the SHA-256 of the file."""
    rep = validate_submission(df, sample, canvas)
    if not rep.ok:
        raise ValueError("submission failed validation:\n" + rep.summary())
    tmp = filename + ".tmp"
    df.to_csv(tmp, index=False)
    chk = pd.read_csv(tmp, keep_default_na=False)
    assert len(chk) == len(df) and chk.mask_rle.tolist() == df.mask_rle.tolist()
    assert validate_submission(tmp, sample, canvas).ok
    Path(tmp).replace(filename)
    return hashlib.sha256(Path(filename).read_bytes()).hexdigest()


def main(argv=None):
    from .config import Config
    from .data import TestDS, discover

    cfg = Config()
    ap = argparse.ArgumentParser(description="Write submission.csv from trained SurfaceGuard checkpoints")
    ap.add_argument("--input-root", default=cfg.input_root)
    ap.add_argument("--work-dir", default=cfg.work_dir)
    ap.add_argument("--models", nargs="+", default=None, help="checkpoint names; default: those in params.json")
    ap.add_argument("--params", default=None, help="post-processing JSON (default <work-dir>/params.json)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args(argv)

    work = Path(args.work_dir)
    info_json = json.loads(Path(args.params or work / "params.json").read_text())
    names = args.models or info_json["models"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = discover(args.input_root)
    models = [load_checkpoint(work / f"{n}.pt", device, len(info.defects)) for n in names]
    ids = sorted(info.test_imgs)
    pred = predict_test(models, TestDS(info, ids), ids, info_json["params"], info.defects, device,
                        tta=not args.no_tta, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                        rle_offset=info.rle_offset)
    out = info.sub.copy()
    out["mask_rle"] = [pred.get((i, d), " ") for i, d in zip(out.image_id, out.defect_type)]
    sha = save_submission(out, info.sub, str(work / args.out), info.canvas)
    print(f"{work / args.out} written | {len(models)} model(s) | sha256 {sha}")


if __name__ == "__main__":
    main()
