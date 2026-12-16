# Environment Compatibility and Kaggle Troubleshooting Guide

---

## 1. Verified Environment Matrix

| Component | Kaggle Baseline (`2026-11-18`) | Kaggle 3-Model Run (`2026-11-30`) | Hugging Face Space (`2026-11-30`) | Local Verification Host (`macOS`) |
|---|---|---|---|---|
| Python | `3.13.15` | `3.13.15` | `3.12.12` | `3.13.5` (base) / `3.13.9` (`yashenv`) |
| PyTorch | `2.11.0+cu128` | `2.11.0+cu128` | `>=2.8` (ZeroGPU runtime) | `2.13.0` (CPU/MPS) |
| `segmentation-models-pytorch` | Not preinstalled (`None`, installed at runtime) | `0.6.0` (installed via `pip`) | `0.6.0` | Not installed in base env |
| `timm` | `1.0.29` | Installed with `smp` | Installed with `smp` | — |
| `opencv-python` / headless | `4.14.0` | Installed | `opencv-python-headless` | — |
| `numpy` / `pandas` | `2.1.3` / Kaggle default | Kaggle default | Latest compatible | `2.1.3` / `2.2.3` |
| `scikit-learn` / `matplotlib` | `1.6.1` / Kaggle default | Kaggle default | — | `1.6.1` / `3.10.0` |
| `wandb` | `0.28.1` | `0.28.1` | Not required | — |
| `gradio` / `spaces` | Not required | Not required | `gradio 6.33.0` / `spaces 0.52.1` | — |
| Accelerator | `2x Tesla T4` (15.6 GB each; uses GPU 0) | `Tesla T4` (15.6 GB) | `zero-a10g` (ZeroGPU) | Apple Silicon CPU |

> **Python compatibility:** `pyproject.toml` requires `requires-python >= 3.10`. Verified across Python `3.12.12` (HF Space) and `3.13.5`–`3.13.15` (local & Kaggle).

---

## 2. Observed Kaggle & Deployment Errors and Solutions

All issues below are documented from actual executed runs in `notebooks/kaggle_runs/`, `src/surfaceguard/`, local `~/Downloads` notebooks, and live HF Space checks.

### Issue 1: `ModuleNotFoundError: No module named 'segmentation_models_pytorch'`
* **Observed in:** `2026-11-18_unet_resnet34_baseline.ipynb` (`packages: {'segmentation-models-pytorch': None}`).
* **Cause:** Kaggle's default container does not preinstall `segmentation-models-pytorch`.
* **Solution:**
  1. Ensure **Internet = On** in Kaggle Notebook Settings (needed for both `pip install` and downloading ImageNet ResNet weights).
  2. Keep the notebook auto-install guard (`pip install -q segmentation-models-pytorch==0.6.0`).
  3. For offline Kaggle submissions, attach a Kaggle utility/wheel dataset containing `segmentation-models-pytorch` and pretrained weights (`pretrained=False` when loading local `.pt` checkpoints).

### Issue 2: `RuntimeError: WANDB_API_KEY not found in Kaggle Secrets / environment`
* **Observed in:** `2026-11-18_unet_resnet34_baseline.ipynb` (cell 20: `!! W&B DISABLED for this run`) and `dl-23f2004827-notebook-t32026.ipynb`.
* **Cause:** The `WANDB_API_KEY` Kaggle Secret was not attached to the notebook session, or Internet was disabled.
* **Solution:**
  * In Kaggle: **Add-ons -> Secrets -> Add `WANDB_API_KEY`**, and toggle the checkbox ON for the notebook.
  * In `src/surfaceguard/train.py`: pass `--no-wandb` to automatically fall back to `LocalRun` (`outputs/local_<run>.jsonl`) without failing.
  * In `DL-23f2004827-notebook-t32026-final.ipynb`: note that cell 21 explicitly asserts `WB_STATUS["environment"] == "online"` when `CFG.use_wandb=True`; set `CFG.use_wandb = False` (or `DEBUG = True`) if running offline.

### Issue 3: `wandb.errors.CommError: the provided API key cannot access this resource, check credentials`
* **Observed in:** `dl-23f2004827-notebook-t32026 (1..13).ipynb` (cell 24).
* **Cause:** Invalid/expired `WANDB_API_KEY` or mismatch between the API key's W&B account and `wandb_entity = "23f2004827-dl-genai-project"`.
* **Solution:** Verify the W&B key belongs to an account with write permission on `23f2004827-dl-genai-project/23f2004827-t32026`, or unset `wandb_entity` to log under the default personal entity.

### Issue 4: Kaggle `CUDA out of memory` (`OutOfMemoryError`)
* **Observed in:** Earlier Kaggle notebooks in `~/Downloads` (`GPU 0 has a total capacity of 14.56 GiB`).
* **Cause:** `Unet_resnet34_up2` upscales `128 x 800` inputs `2x` to `256 x 1600`, substantially increasing activation memory during training and 4-view TTA evaluation.
* **Solution:**
  * Reduce batch size (`--batch-size 8` instead of `16`).
  * Ensure `gc.collect()` and `torch.cuda.empty_cache()` run between sequential model jobs (`train.py`, end of `train_job`, lines 178–180).
  * Use `FPN_resnet18_up1` (`up=1`) as a lower-VRAM alternative.

### Issue 5: Kaggle 12-Hour Session Timeout (`time limit reached` / truncated runs)
* **Observed in:** `2026-11-30_three_model_comparison.ipynb` (each `Unet_resnet34_up2` epoch took ~`20.7 min` on Tesla T4; 8 epochs + TTA + comparison + 2 smaller models took `4 h 01 min`).
* **Cause:** Running all 4 jobs in `RUN_PLAN` (22 + 10 + 10 + 22 epochs) in a single Kaggle session can approach the 12-hour limit (`~7.6 hours` just for 22 epochs of 1 fold of U-Net `up=2`).
* **Solution:**
  * `CFG.session_hours = 11.5` and per-job `minutes` budgets (`250 / 50 / 50 / 250`) stop epochs cleanly before session termination and preserve the best `.pt` checkpoint.
  * When running `surfaceguard.train`, split folds across sessions via `--runs unet_r34_fold0` and `--runs unet_r34_fold1`.

### Issue 6: `OneCycleLR` Crash on Short / Debug Runs (`total_steps` vs `pct_start`)
* **Observed & fixed in:** Commit `745cebb` (`fix(train): keep OneCycleLR valid for short training runs`).
* **Cause:** `OneCycleLR` divides by the length of its warm-up phase, which ends at step `pct_start * total_steps - 1`. With very few steps (e.g. 10 steps and `pct_start=0.1`) that phase has zero length and `step()` raises `ZeroDivisionError`. A training split smaller than one batch gives 0 steps.
* **Solution:** `make_scheduler()` in `train.py` raises the warm-up fraction just enough for short runs, uses a constant LR below 4 steps and raises a clear error for 0 steps; full-size runs keep `pct_start=0.1`. Covered by `tests/test_regressions.py`. (Separately, `train.py` line 138 skips `sched.step()` / `ema.update()` when AMP skipped an optimizer step.)

### Issue 7: OpenCV / PyTorch DataLoader Multiprocessing Deadlock
* **Cause:** OpenCV spawns internal thread pools that deadlock when forked inside PyTorch `DataLoader(num_workers=4)`.
* **Solution:** Keep `cv2.setNumThreads(0)` in Kaggle notebooks (present in cell 3 of `DL-23f2004827-notebook-t32026-final.ipynb`) or run with `--num-workers 0` on macOS/Windows if `DataLoader` hangs.

### Issue 8: `torch.load` Unpickling Errors in PyTorch >= 2.6
* **Cause:** PyTorch >= 2.6 switched `torch.load(..., weights_only=...)` default to `True`.
* **Solution:** All checkpoints saved by `save_checkpoint` store pure state dicts + primitive metadata (`arch`, `encoder`, `up`, `gray`, `pretrained`, `fold`) and load cleanly with `weights_only=True`.

### Issue 9: Hugging Face ZeroGPU Anonymous Quota / Worker Error
* **Observed on live Space (`2026-12-10`):** Anonymous API callers hit `ZeroGPU quota exceeded` after 3 rapid requests, and intermittent `ZeroGPU worker error: AssertionError` can occur during worker startup.
* **Solution:** Pass `X-HF-Authorization: Bearer $HF_TOKEN` for API calls or run locally on CPU/MPS/CUDA (`python deployment/app.py`, where `to_device()` falls back cleanly to CPU when `SPACE_ID` is unset).
