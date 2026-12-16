"""Integrity checks for the competition data, model checkpoints and submission files.

CLI:
    python -m surfaceguard.validation dataset --input-root /path/to/competition [--full]
    python -m surfaceguard.validation checkpoint outputs/unet_r34_fold0.pt outputs/params.json
    python -m surfaceguard.validation submission outputs/submission.csv --sample /path/to/sample_submission.csv

Every check returns a :class:`Report`; ``report.ok`` is False if any error was found. The CLI exits
with status 1 on errors, so it can gate a Kaggle run or a CI job.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import DEFECTS

TRAIN_COLUMNS = ["image_id", "defect_type", "mask_rle"]
SUBMISSION_COLUMNS = ["ID", "image_id", "defect_type", "mask_rle"]


@dataclass
class Report:
    name: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, msg: str, examples=None, limit: int = 5):
        self.errors.append(msg + (f" (e.g. {list(examples)[:limit]})" if examples is not None else ""))

    def warn(self, msg: str):
        self.warnings.append(msg)

    def to_dict(self) -> Dict:
        return dict(name=self.name, ok=self.ok, errors=self.errors, warnings=self.warnings, stats=self.stats)

    def summary(self) -> str:
        lines = [f"[{'OK' if self.ok else 'FAIL'}] {self.name}"]
        lines += [f"  error:   {e}" for e in self.errors] + [f"  warning: {w}" for w in self.warnings]
        lines += [f"  {k}: {v}" for k, v in self.stats.items()]
        return "\n".join(lines)


def rle_problem(rle: str, canvas: int, offset: int = 1) -> Optional[str]:
    """Return a description of what is wrong with a non-empty RLE string, or None if it is valid."""
    try:
        r = np.array(rle.split(), dtype=np.int64)
    except ValueError:
        return "non-integer value"
    if len(r) % 2:
        return "odd number of values"
    st, ln = r[0::2] - offset, r[1::2]
    if (st < 0).any() or (ln <= 0).any():
        return "negative start or non-positive length"
    if (st + ln > canvas).any():
        return "run outside the image"
    if (st[1:] < st[:-1] + ln[:-1]).any():
        return "runs overlap or are unsorted"
    return None


def _find(root: str, name: str) -> Optional[str]:
    hits = sorted(glob.glob(f"{root}/**/{name}", recursive=True))
    return hits[0] if hits else None


def _images(root: str, folder: str) -> Dict[str, str]:
    return {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{root}/**/{folder}/*.jpg", recursive=True)}


def validate_dataset(input_root: str, full: bool = False, sample: int = 200, expected_hw=(128, 800)) -> Report:
    """Check the competition files and the training annotations.

    Checks: required files and columns; known defect types; no duplicate (image, defect) rows;
    every annotated image exists and every training image is annotated; RLE strings are well formed
    and inside the image; images are readable, of one size and grayscale (first ``sample`` images,
    or all with ``full=True``); the sample submission covers every test image and defect exactly once;
    train and test ids are disjoint.
    """
    import cv2

    rep = Report("dataset")
    train_csv, sub_csv = _find(input_root, "train.csv"), _find(input_root, "sample_submission.csv")
    train_imgs, test_imgs = _images(input_root, "train"), _images(input_root, "test")
    for label, value in [("train.csv", train_csv), ("sample_submission.csv", sub_csv),
                         ("train/*.jpg", train_imgs), ("test/*.jpg", test_imgs)]:
        if not value:
            rep.error(f"{label} not found under {input_root}")
    if not rep.ok:
        return rep

    tr = pd.read_csv(train_csv, keep_default_na=False, dtype=str)
    sub = pd.read_csv(sub_csv, keep_default_na=False, dtype=str)
    missing_cols = [c for c in TRAIN_COLUMNS if c not in tr.columns]
    if missing_cols:
        rep.error(f"train.csv lacks required columns {missing_cols} (has {list(tr.columns)})")
        return rep
    extra_cols = [c for c in tr.columns if c not in TRAIN_COLUMNS]  # the real file also has width/height
    if list(sub.columns) != SUBMISSION_COLUMNS:
        rep.error(f"sample_submission.csv columns {list(sub.columns)} != {SUBMISSION_COLUMNS}")
        return rep

    # annotations
    tr["mask_rle"] = tr["mask_rle"].str.strip()
    bad_types = sorted(set(tr.defect_type) - set(DEFECTS))
    if bad_types:
        rep.error("unknown defect types in train.csv", bad_types)
    dup = tr[tr.duplicated(["image_id", "defect_type"], keep=False)]
    pos = tr[tr.mask_rle != ""]
    dup_pos = pos[pos.duplicated(["image_id", "defect_type"], keep=False)]
    if len(dup_pos):
        rep.error(f"{len(dup_pos)} non-empty rows share an (image_id, defect_type) pair",
                  dup_pos.image_id.unique())
    elif len(dup):
        rep.warn(f"{len(dup)} duplicate (image_id, defect_type) rows, all with empty masks")
    missing = sorted(set(tr.image_id) - set(train_imgs))
    if missing:
        rep.error(f"{len(missing)} annotated images have no file in train/", missing)
    unannotated = sorted(set(train_imgs) - set(tr.image_id))
    if unannotated:
        rep.warn(f"{len(unannotated)} training images have no row in train.csv (treated as defect-free)")

    starts = [int(r.split()[0]) for r in pos.mask_rle]
    offset = 0 if starts and min(starts) == 0 else 1
    h, w = expected_hw
    bad_rle = [(r.image_id, r.defect_type, p) for r in pos.itertuples()
               if (p := rle_problem(r.mask_rle, h * w, offset))]
    if bad_rle:
        rep.error(f"{len(bad_rle)} malformed RLE strings in train.csv", bad_rle)

    # images
    ids = sorted(train_imgs)
    check = ids if full else ids[:sample]
    shapes, unreadable, colour = {}, [], []
    for i in check + sorted(test_imgs)[: (len(test_imgs) if full else sample)]:
        im = cv2.imread(train_imgs.get(i) or test_imgs[i], cv2.IMREAD_COLOR)
        if im is None:
            unreadable.append(i)
            continue
        shapes[im.shape[:2]] = shapes.get(im.shape[:2], 0) + 1
        if max(np.abs(im[..., 0].astype(int) - im[..., 1]).max(), np.abs(im[..., 0].astype(int) - im[..., 2]).max()) > 3:
            colour.append(i)
    if unreadable:
        rep.error(f"{len(unreadable)} images cannot be read", unreadable)
    if len(shapes) > 1:
        rep.error(f"images have different sizes: {shapes}")
    elif shapes and next(iter(shapes)) != tuple(expected_hw):
        rep.error(f"image size {next(iter(shapes))} != expected {tuple(expected_hw)}")
    if colour:
        rep.warn(f"{len(colour)} images are not grayscale (the models use one channel)")

    # sample submission / test set
    if sub.duplicated(["image_id", "defect_type"]).any():
        rep.error("sample_submission.csv has duplicate (image_id, defect_type) rows")
    if set(sub.image_id) != set(test_imgs):
        rep.error("sample_submission.csv image ids do not match test/*.jpg",
                  sorted(set(sub.image_id) ^ set(test_imgs)))
    per_img = sub.groupby("image_id").defect_type.nunique()
    if (per_img != len(DEFECTS)).any():
        rep.error("some test images do not have one row per defect type", per_img[per_img != len(DEFECTS)].index)
    overlap = sorted(set(train_imgs) & set(test_imgs))
    if overlap:
        rep.error(f"{len(overlap)} ids are in both train and test", overlap)

    n = len(ids)
    rep.stats = dict(
        train_images=n, test_images=len(test_imgs), annotation_rows=len(tr), positive_masks=len(pos),
        defect_free_images=int(n - pos.image_id.nunique()),
        images_with_defect_pct={d: round(100 * pos[pos.defect_type == d].image_id.nunique() / max(n, 1), 1)
                                for d in DEFECTS},
        rle_offset=offset, extra_train_columns=extra_cols, images_checked=len(check) + min(len(test_imgs), len(test_imgs) if full else sample),
        image_sizes={f"{a}x{b}": c for (a, b), c in shapes.items()},
    )
    return rep


CHECKPOINT_KEYS = {"arch", "encoder", "up", "gray", "pretrained", "fold", "state"}
SUPPORTED_ARCHS = {"Unet", "FPN", "ScratchUNet"}
PARAM_KEYS = {"thr", "min_area", "cls_thr"}


def verify_checkpoint(path: str, n_classes: int = len(DEFECTS), input_hw=(128, 800), forward: bool = True) -> Report:
    """Check that a checkpoint written by ``save_checkpoint`` can be rebuilt and run.

    Checks the metadata keys and values, rebuilds the architecture, loads the state dict strictly
    (reporting missing / unexpected / mis-shaped tensors), and optionally runs one forward pass on a
    blank image to confirm the mask and presence output shapes and that outputs are finite. Also
    reports whether the Hugging Face app (``deployment/app.py``, smp models with 1 input channel)
    can serve it.
    """
    import torch

    from .models import build_model, net_forward

    rep = Report(f"checkpoint {os.path.basename(str(path))}")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # corrupt file, pickle with code objects, wrong format
        rep.error(f"cannot load with torch.load(weights_only=True): {e!r}")
        return rep
    if not isinstance(ck, dict) or CHECKPOINT_KEYS - set(ck):
        rep.error(f"missing checkpoint keys {sorted(CHECKPOINT_KEYS - set(ck if isinstance(ck, dict) else {}))}")
        return rep
    if ck["arch"] not in SUPPORTED_ARCHS:
        rep.error(f"unsupported arch {ck['arch']!r} (supported: {sorted(SUPPORTED_ARCHS)})")
        return rep
    if ck["up"] not in (1, 2):
        rep.warn(f"unusual input scale up={ck['up']}")
    in_ch = 1 if ck["gray"] else 3
    try:
        model = build_model(ck["arch"], ck["encoder"], pretrained=False, in_ch=in_ch, n_classes=n_classes, up=ck["up"])
    except Exception as e:
        rep.error(f"cannot build {ck['arch']}/{ck['encoder']}: {e!r}")
        return rep
    own = model.state_dict()
    state = ck["state"]
    missing, unexpected = sorted(set(own) - set(state)), sorted(set(state) - set(own))
    shape = sorted(k for k in set(own) & set(state) if tuple(own[k].shape) != tuple(state[k].shape))
    if missing:
        rep.error(f"{len(missing)} tensors missing from state", missing)
    if unexpected:
        rep.error(f"{len(unexpected)} unexpected tensors in state", unexpected)
    if shape:
        rep.error(f"{len(shape)} tensors have the wrong shape (n_classes={n_classes}?)",
                  [(k, tuple(state[k].shape), tuple(own[k].shape)) for k in shape])
    nonfinite = [k for k, v in state.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if nonfinite:
        rep.error(f"{len(nonfinite)} tensors contain NaN/Inf", nonfinite)
    if not rep.ok:
        return rep
    model.load_state_dict(state)
    model.eval()
    if forward:
        with torch.no_grad():
            seg, cls = net_forward(model, torch.zeros(1, in_ch, *input_hw))
        if tuple(seg.shape) != (1, n_classes, *input_hw) or tuple(cls.shape) != (1, n_classes):
            rep.error(f"output shapes {tuple(seg.shape)}, {tuple(cls.shape)} != "
                      f"{(1, n_classes, *input_hw)}, {(1, n_classes)}")
        elif not (torch.isfinite(seg).all() and torch.isfinite(cls).all()):
            rep.error("forward pass produced NaN/Inf")
    deployable = ck["arch"] in {"Unet", "FPN"} and ck["gray"]
    if not deployable:
        rep.warn("deployment/app.py cannot serve this checkpoint (it builds smp models with 1 input channel)")
    rep.stats = dict(arch=ck["arch"], encoder=ck["encoder"], up=ck["up"], gray=ck["gray"], pretrained=ck["pretrained"],
                     fold=ck["fold"], parameters_m=round(sum(q.numel() for q in model.parameters()) / 1e6, 2),
                     forward_checked=forward, deployable_in_app=deployable)
    return rep


def verify_params(path: str, defects=DEFECTS, check_checkpoints: bool = True) -> Report:
    """Check a ``params*.json`` written by ``make_submission`` (post-processing per class + model list)."""
    rep = Report(f"params {os.path.basename(str(path))}")
    try:
        info = json.loads(open(path).read())
    except (OSError, ValueError) as e:
        rep.error(f"cannot read JSON: {e!r}")
        return rep
    models, params = info.get("models"), info.get("params")
    if not models or not isinstance(models, list):
        rep.error("'models' must be a non-empty list of checkpoint names")
    if not isinstance(params, dict):
        rep.error("'params' must map each defect class to thr / min_area / cls_thr")
        return rep
    for d in defects:
        p = params.get(d)
        if not isinstance(p, dict) or PARAM_KEYS - set(p):
            rep.error(f"{d}: needs keys {sorted(PARAM_KEYS)}, got {p}")
            continue
        if not 0 < p["thr"] < 1 or not 0 <= p["cls_thr"] <= 1:
            rep.error(f"{d}: thr / cls_thr outside (0, 1): {p}")
        if p["min_area"] < 0:
            rep.error(f"{d}: negative min_area")
    if check_checkpoints and models:
        root = os.path.dirname(os.path.abspath(path))
        absent = [m for m in models if not os.path.isfile(os.path.join(root, f"{m}.pt"))]
        if absent:
            rep.error(f"checkpoints listed but not next to {os.path.basename(path)}", [f"{m}.pt" for m in absent])
    rep.stats = dict(models=models, objective=info.get("objective"), oof_images=info.get("oof_images"))
    return rep


def validate_submission(sub, sample, canvas: int = 128 * 800, offset: int = 1,
                        allow_all_empty: bool = False) -> Report:
    """Check a submission (path or DataFrame) against the competition's sample submission.

    Checks: exact columns; same rows as the sample in the same order (ID, image_id, defect_type);
    no duplicates; no missing values; every non-empty ``mask_rle`` is a valid column-major RLE inside
    the image; an empty mask is blank or a single space. Also flags a file whose masks are all empty.
    """
    rep = Report("submission")

    def read(x):
        return x.copy() if isinstance(x, pd.DataFrame) else pd.read_csv(x, keep_default_na=False, dtype=str)

    try:
        df, ref = read(sub), read(sample)
    except Exception as e:
        rep.error(f"cannot read CSV: {e!r}")
        return rep
    if list(df.columns) != SUBMISSION_COLUMNS:
        rep.error(f"columns {list(df.columns)} != {SUBMISSION_COLUMNS}")
        return rep
    if len(df) != len(ref):
        rep.error(f"{len(df)} rows, sample submission has {len(ref)}")
    else:
        keys = ["ID", "image_id", "defect_type"]
        diff = (df[keys].astype(str).values != ref[keys].astype(str).values).any(1)
        if diff.any():
            rep.error(f"{int(diff.sum())} rows differ from the sample in ID / image_id / defect_type or order",
                      df.ID[diff])
    if df.duplicated(["image_id", "defect_type"]).any():
        rep.error("duplicate (image_id, defect_type) rows", df.ID[df.duplicated(["image_id", "defect_type"])])
    if df.isna().any().any():
        rep.error("missing values (write empty masks as a single space)")
        df = df.fillna("")
    rle = df.mask_rle.astype(str)
    nonempty = rle.str.strip() != ""
    bad = [(i, p) for i, r in zip(df.ID[nonempty], rle[nonempty]) if (p := rle_problem(r, canvas, offset))]
    if bad:
        rep.error(f"{len(bad)} invalid RLE strings", bad)
    if not nonempty.any() and not allow_all_empty:
        rep.error("all masks are empty")
    rep.stats = dict(rows=len(df), nonempty_masks=int(nonempty.sum()),
                     nonempty_by_class={d: int((nonempty & (df.defect_type == d)).sum()) for d in DEFECTS},
                     images_with_any_defect=int(df.image_id[nonempty].nunique()))
    return rep


def _print(rep: Report, as_json: bool) -> int:
    print(json.dumps(rep.to_dict(), indent=2, default=str) if as_json else rep.summary())
    return 0 if rep.ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SurfaceGuard integrity checks")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("dataset", help="competition files and training annotations")
    d.add_argument("--input-root", default=os.environ.get("SG_INPUT_ROOT", "/kaggle/input"))
    d.add_argument("--full", action="store_true", help="read every image, not only the first 200 per split")
    c = sp.add_parser("checkpoint", help="checkpoint(s) and params.json compatibility")
    c.add_argument("paths", nargs="+", help="*.pt checkpoints and/or params*.json files")
    c.add_argument("--no-forward", action="store_true", help="skip the forward pass")
    s = sp.add_parser("submission", help="submission.csv format and RLE validity")
    s.add_argument("csv")
    s.add_argument("--sample", required=True, help="the competition's sample_submission.csv")
    s.add_argument("--height", type=int, default=128)
    s.add_argument("--width", type=int, default=800)
    args = ap.parse_args(argv)
    if args.cmd == "submission":
        return _print(validate_submission(args.csv, args.sample, args.height * args.width), args.json)
    if args.cmd == "dataset":
        return _print(validate_dataset(args.input_root, full=args.full), args.json)
    if args.cmd == "checkpoint":
        reps = [verify_params(p) if p.endswith(".json") else verify_checkpoint(p, forward=not args.no_forward)
                for p in args.paths]
        return max(_print(r, args.json) for r in reps)
    return 2


if __name__ == "__main__":
    sys.exit(main())
