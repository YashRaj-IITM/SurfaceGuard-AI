# Milestone mapping (course guideline Section 8)

The course defines five technical milestones (guideline document, Sept-26, Section 8). This page links each
requirement to the reconstructed milestone notebook, the code that implements it, and the genuine historical
evidence.

> **Note (2026-12-16).** The `milestone-1` to `milestone-5` branches are not part of the public repository
> snapshot; they belong to the original course repository. The dates here were corrected from 2026-11-30 to 2026-12-10
> to match the `added-2026-12-10` markers inside the milestone notebooks and the final notebook's papermill metadata.
> See the correction in the main README about later rewritten branch dates.

**About the milestone notebooks and branches.** `notebooks/milestone-{1..5}.ipynb` and the branches
`milestone-1` to `milestone-5` were **created retrospectively on 2026-12-10 (UTC)**. They are not the original
milestone submissions. Each notebook is built from **verbatim** cells of the final consolidated notebook
(`notebooks/DL-23f2004827-notebook-t32026-final.ipynb`, unchanged), in their original order, plus a short
driver cell and, in milestone 1, clearly marked analysis cells added on 2026-12-10. The notebooks were
syntax-checked and dependency-ordered by static analysis but **not executed**, and contain no outputs.
Genuine executed runs, with their original outputs and metadata, are kept separately in
`notebooks/kaggle_runs/`.

| Milestone (deadline) | Notebook | Branch note | Genuine evidence |
|---|---|---|---|
| 1. Data understanding, defect exploration & metrics (Oct 21) | [milestone-1.ipynb](../../notebooks/milestone-1.ipynb) | [milestone-1.md](milestone-1.md) | [2026-10-20 dataset listing run](../../notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb) |
| 2. Segmentation pipeline & first submission (Oct 28) | [milestone-2.ipynb](../../notebooks/milestone-2.ipynb) | [milestone-2.md](milestone-2.md) | [2026-11-18 baseline run](../../notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb), [summary](../../experiments/2026-11-18_unet_resnet34_baseline/summary.md) |
| 3. Transfer learning & stronger models (Nov 4) | [milestone-3.ipynb](../../notebooks/milestone-3.ipynb) | [milestone-3.md](milestone-3.md) | [2026-11-30 three-model run](../../notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb), [records](../../experiments/2026-11-30_three_model_comparison/) |
| 4. Training improvements & optimization (Nov 11) | [milestone-4.ipynb](../../notebooks/milestone-4.ipynb) | [milestone-4.md](milestone-4.md) | 2026-11-30 run: [per-epoch history](../../experiments/2026-11-30_three_model_comparison/history.json) |
| 5. Post-processing & ensembling (Nov 18) | [milestone-5.ipynb](../../notebooks/milestone-5.ipynb) | [milestone-5.md](milestone-5.md) | [Executed final notebook](../../notebooks/DL-23f2004827-notebook-t32026-final.ipynb) (2-fold TTA & OOF, `2026-12-10`), [final run records](../../experiments/2026-12-10_final_two_fold_run/), and [technical report](../../reports/SurfaceGuard_AI_23f2004827_Report.pdf) |

Section numbers below refer to the final notebook's headings (also kept in the milestone notebooks). The
modular equivalents are in `src/surfaceguard/`.

## Milestone 1: Data understanding, defect exploration & metrics

| Requirement | Notebook section / function | Status |
|---|---|---|
| Image loading, normalization | §2 `index_images`, `find_one`; §5 `read_img`, `to_tensor`, `MEAN`/`STD` | covered |
| Explore defect categories; decode RLE; visualise regions | §3 `rle_decode`; §4 class balance, `overlay`, sample strips | covered |
| Defect co-occurrence | §4 co-occurrence matrix | covered |
| Pixel-level spatial overlap between classes | added cell (a) | **added 2026-12-10**, not in the final notebook |
| Aspect-ratio distortion | added cell (b) | **added 2026-12-10** |
| Intensity vs texture defects | added cell (c): intensity difference and 5x5 local-std ratio inside vs outside masks | **added 2026-12-10** |
| Naive Dice vs competition metric | §6 `score_from_stats`; added demo cell | covered; demo **added 2026-12-10** |
| Minimum-area noise filtering | §6 `MIN_AREAS` grid; added cell (d) area percentiles | covered |
| Stratified train/validation split | §5 `StratifiedKFold` on the 4-bit defect pattern, calibration/holdout halves | covered |
| Starter baseline; decision thresholds | threshold effect: added demo on ground truth; starter *model*: milestone 2 and the genuine 2026-11-18 run | **partial**: no starter model in milestone-1 |

## Milestone 2: Segmentation pipeline & first submission

| Requirement | Notebook section / function | Status |
|---|---|---|
| `Dataset` / `DataLoader` | §5 `SegDS`, `TestDS`, `worker_init`; DataLoaders in §8 `train_job` | covered |
| W&B tracking | §8 `wb_login`, `wb_start`, `wb_finish` (`LocalRun` fallback) | covered |
| Augmentations (flips, contrast, brightness) | §5 `SegDS(train=True)` | covered |
| Validation split for rare defects | §5 stratified folds | covered |
| Baseline U-Net | §7 `ScratchUNet`, trained by the driver | covered |
| RLE conversion and first submission | §3 `rle_encode`; §9 `predict_test`, `save_submission`, `make_submission([name])` | covered (single model) |

## Milestone 3: Transfer learning & stronger models

| Requirement | Notebook section / function | Status |
|---|---|---|
| Encoder-decoder architectures | §7 `ScratchUNet`, `build_model` (smp `Unet`, `FPN`); [architecture docs](../architecture/) | covered |
| Pretrained backbones | §7 ImageNet ResNet34 (U-Net + scSE) and ResNet18 (FPN) | covered |
| Grayscale input adaptation | §7 `in_channels=1` | covered |
| Output head (multi-label sigmoid vs softmax) | §7 4 sigmoid mask logits + auxiliary presence head; multi-label because defects co-occur | covered; softmax not tried |
| BCE, Dice and combinations | §7 `criterion` (BCE + Dice + 0.5 Lovász + 0.3 presence BCE) | covered; individual losses not ablated |
| Model comparison | driver + §12 holdout table, W&B comparison table | covered |

## Milestone 4: Training improvements & optimization

| Requirement | Notebook section / function | Status |
|---|---|---|
| Class imbalance | §5 `sample_weight` + `WeightedRandomSampler`; presence head | covered |
| LR scheduling, early stopping | §8 AdamW (encoder/decoder LRs), OneCycleLR, patience 8 | covered |
| AMP and batch size | §8 `torch.autocast`, `make_scaler`, batch 16, gradient clipping 5 | covered |
| EMA | §7 `EMA` (0.998) | covered |
| Validation Dice / overfitting | §11 training curves | covered |
| Error analysis (missed defects vs noisy boundaries) | §14 lowest-Dice positives and largest false positives | covered |

## Milestone 5: Post-processing & ensembling

| Requirement | Notebook section / function | Status |
|---|---|---|
| Tuned probability thresholds | §6 `tune_per_class`, `tune_pooled` (per-class `thr`) | covered |
| Component area filtering | §6 `min_area` on the **total** predicted area per class + presence gate `cls_thr` | **partial**: total-area filtering only. Connected-component filtering is **not implemented** (no per-component sizes are computed). |
| TTA (flips) | §7 `ens_forward`, 4 flip views | covered |
| Combining models / checkpoints | §9-10 fold-0 + fold-1 ensemble; EMA weights | covered |
| OOF evaluation | §13 | covered |
| Reliable inference within Kaggle limits | §10 session-time budget; §9 `save_submission` validation; §15 test predictions | covered |

## Remaining gaps

* The milestone notebooks are reconstructions; the original milestone notebooks and milestone reports do not exist.
* Milestone 1 has no starter *model* of its own; milestone 2 (and the 2026-11-18 run) provide it.
* Connected-component filtering (milestone 5) is not implemented.
* Softmax heads and individual loss terms (milestone 3) were not compared experimentally.
* The executed full 2-fold notebook (`2026-12-10`) is in `notebooks/DL-23f2004827-notebook-t32026-final.ipynb`, while the reconstructed `notebooks/milestone-5.ipynb` stays unexecuted.
