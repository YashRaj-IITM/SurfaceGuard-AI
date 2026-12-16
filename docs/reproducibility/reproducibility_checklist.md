# Experiment Reproducibility Checklist

**Project:** SurfaceGuard AI (`dl-genai-project-26-t1`) · **Student:** Yash Raj (`23f2004827`)  
**Reference pipeline:** `notebooks/DL-23f2004827-notebook-t32026-final.ipynb` and `src/surfaceguard/`

---

## 1. Data & Split Provenance

- [x] **Dataset counts verified (Kaggle notebook logs in `notebooks/kaggle_runs/`):**
  - Training images: `11,393` (`128 x 800`, 8-bit grayscale `.jpg`)
  - Test images: `3,000` (`128 x 800`, 8-bit grayscale `.jpg`)
  - `train.csv` rows: `45,572` (`11,393 x 4` classes)
  - `sample_submission.csv` rows: `12,000` (`3,000 x 4` classes)
- [x] **Class balance recorded:** `defect_a` (`1,081`, 9.49%), `defect_b` (`313`, 2.75%), `defect_c` (`4,100`, 35.99%), `defect_d` (`1,707`, 14.98%); `48.4%` defect-free images; `84.2%` empty pairs.
- [x] **Deterministic CV split (`src/surfaceguard/data.py`):**
  - `n_folds = 5`, `seed = 42`, `StratifiedKFold` on 4-bit defect co-occurrence string (combos with `<5` occurrences grouped as `"rare"`).
  - Fold-0 validation (`2,279` images) split `50/50` (`random_state=42`, stratified on any-defect presence) into **Calibration (`1,139`)** and **Holdout (`1,140`)**.
- [x] **RLE format unit-tested (`tests/test_rle_metrics.py`):** 1-based, column-major (`order="F"`), empty mask encoded as `" "` in CSVs, verified by round-trip tests.

---

## 2. Code, Hyperparameters, and Randomness Controls

- [x] **Global seeding (`train.seed_everything`):** `random`, `numpy`, `torch`, `torch.cuda.manual_seed_all` seeded with `cfg.seed + fold` (`42 + fold`); DataLoader workers seeded via `worker_init`.
- [x] **All hyper-parameters centralized in `src/surfaceguard/config.py`:**
  - `batch_size=16`, `lr=3e-4`, `decoder_lr_mult=3.0`, `weight_decay=1e-4`, `lovasz_w=0.5`, `presence_w=0.3`, `ema_decay=0.998`, `grad_clip=5.0`, `patience=8`, `tta=True`, `crop_w=800`.
- [ ] **Full determinism caveat:** `torch.backends.cudnn.benchmark = True` is enabled in `train.py` line 253 (faster on T4, non-deterministic cuDNN kernel selection across runs), and `torch.use_deterministic_algorithms(True)` is not enforced.
- [x] **Dependencies documented:** `requirements.txt` (`segmentation-models-pytorch==0.6.0`), `pyproject.toml`, and `deployment/requirements.txt`.
- [ ] **Strict upper-bound pinning:** Only `segmentation-models-pytorch==0.6.0` is exact-pinned; `torch`, `numpy`, `opencv-python-headless`, and `spaces` lack upper bounds.

---

## 3. Experiment Tracking & Artifacts

- [x] **Executed Kaggle notebooks archived unmodified with outputs:**
  - `notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb`
  - `notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb`
  - `notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb`
- [x] **Extracted 2026-11-30 artifacts (`experiments/2026-11-30_three_model_comparison/`):**
  - `model_comparison_holdout.csv` (1,140 holdout images)
  - `history.json` (per-epoch train loss & calibration scores)
  - `wandb_runs.json` (`u695bdp4`, `247y4wg1`, `sill396o` under `23f2004827-dl-genai-project/23f2004827-t32026`)
- [x] **Checkpoint metadata schema standardized (`models/README.md`):**
  - Keys: `arch`, `encoder`, `up`, `gray`, `pretrained`, `fold`, `state`.
  - Verified against local `unet_r34_fold0.pt` (`arch=Unet`, `encoder=resnet34`, `up=2`, `gray=True`, `pretrained=True`, `fold=0`, `340` tensors / `24,565,629` params).
- [x] **Calibration & submission integrity recorded (`params.json`):**
  - `models: ["unet_r34_fold0"]`, `objective: "pooled"`, `oof_images: 2279`, `sha256: "40005e13a77d79a86ac48e01c3112c00b4d8bf60c9b0355a9afeb7eef46b97bf"`.

---

## 4. Known Reproducibility Gaps (Explicitly Disclosed)

- [x] **Final consolidated notebook executed (run 2026-12-10, added to the original repository 2026-12-11 in `8723d85`):** `notebooks/DL-23f2004827-notebook-t32026-final.ipynb` is now the executed Kaggle run of 2026-11-30 (outputs and metadata intact); results are extracted reproducibly by `scripts/extract_final_run.py` into `experiments/2026-12-10_final_two_fold_run/`.
- [ ] **Modular `src/surfaceguard/` full training run pending:** `src/surfaceguard` reproduces the final notebook and passes CPU unit tests (`tests/`) and a synthetic-data smoke run, but has not yet been executed end-to-end on the full Kaggle dataset.
- [ ] **Two-fold HF deployment incomplete:** Live Space `YashRaj1812/SurfaceGuard-AI` currently serves 1 fold (`unet_r34_fold0.pt` + `params.json`); `unet_r34_fold1.pt` and `params_2model.json` are not yet uploaded.
- [ ] **Earlier leaderboard provenance (`0.6838` / `0.68377`):** The pre-execution v1 report (Git history `31428ed`, §6.2) notes that the generating checkpoint for the `0.68377` CSV is not established, while [`reports/README.md`](../../reports/README.md) clarifies that the canonical 6-page report's `0.6838` (OOF `0.7313`) Kaggle score belongs to an earlier `2026-11-18` two-fold run rather than the `2026-12-10` run (`0.7431` OOF).
- [ ] **Local proxy vs. Kaggle metric:** `src/surfaceguard/metrics.py` is an unverified local proxy (`0.70*fg_dice + 0.20*fp_score + 0.10*empty_acc`) because the official Kaggle false-positive formula was not published.

---

## 5. Quick Pre-Run Verification Commands

```bash
# 0. Check the competition files before a long run (exit status 1 on errors)
python -m surfaceguard.validation dataset --input-root /path/to/competition

# 1. Verify RLE, metrics, and regression unit tests (CPU only)
PYTHONPATH=src python -m pytest -q tests

# 2. Verify Kaggle run extraction script matches stored experiment CSV/JSON
python scripts/extract_kaggle_run.py \
    notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb \
    /tmp/verify_extract

# 3. Smoke-test training CLI on 1 epoch without W&B
python -m surfaceguard.train \
    --input-root /path/to/competition \
    --work-dir /tmp/sg_smoke \
    --runs unet_r34_fold0 \
    --epochs 1 \
    --no-wandb \
    --no-submission
```
