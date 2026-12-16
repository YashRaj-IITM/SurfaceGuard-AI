# SurfaceGuard AI — Project Development History

**Repository:** `23f2004827/dl-genai-project-26-t1`  
**Student:** Yash Raj (`23f2004827`) · IIT Madras BS, BSDA2001P Introduction to DL and GenAI Project (T3-2026)

> **Chronological & Forensic Note:**  
> SurfaceGuard AI was developed and executed primarily in Kaggle notebooks between **October 20 and November 30, 2026**. In Git history, the repository contains **3 original commits on October 20, 2026**, a 51-day gap with no commits during active November experimentation, and **retrospective modularization, notebook archiving, validation, deployment, and CI commits on November 30, 2026**. No commit timestamps or notebook execution metadata were rewritten. This document separates **verified original development/execution dates** from **retrospective Git commit dates** and resolves cross-project attribution ambiguities found in local archives.

> **Errata (added 2026-12-16; the original text below is kept unchanged).**
> 1. **Final run date.** The final consolidated notebook ran on **2026-12-10**, 10:39:58–18:52:33 UTC (its
>    `metadata.papermill`, also recorded in `experiments/2026-12-10_final_two_fold_run/provenance.json`), not on
>    2026-11-30. The genuine 2026-11-30 run is the three-model comparison (13:19–17:20 UTC). Development therefore spans
>    2026-10-20 to 2026-12-10. The "2026-11-30" row and the "Addendum (2026-11-30)" heading below refer to 2026-12-10.
> 2. **Hugging Face Space.** The Space was created on 2026-12-10 at 14:36:57 UTC. It served fold 0 only from
>    15:17 UTC (`e1b8329`) and the two-fold ensemble from 20:26 UTC (`2344ea2`).
> 3. **Milestone branches.** Pre-rewrite references in the local clone of the original course repository record the
>    `milestone-1` to `milestone-5` branches at 2026-12-11 01:09–01:10 IST. Later copies of the same branches carry
>    author and committer dates of 2026-11-16 to 2026-11-18, and a `main` commit dated 2026-11-30 12:25 IST refers to
>    the 2026-12-10 final run. Those dates are not creation dates, so the statement below that no commit was
>    backdated does not hold for those copies. None of that history is in the public repository, which is a
>    single-commit snapshot (`1ed1ec7`, 2026-12-16). Hashes cited below refer to the original course repository.

## Examiner quick reference

Evidence that can be checked independently of Git commit dates:

| Date | Evidence in this repository | External evidence |
|---|---|---|
| 2026-10-20 | [`notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb`](notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb) (`metadata.papermill` timestamps); original commits `d901e7c`, `c29d752`, `1e6d4b0` | Kaggle version history |
| 2026-11-18 | [`notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb`](notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb) (per-cell `metadata.execution` timestamps); [summary](experiments/2026-11-18_unet_resnet34_baseline/summary.md) | Kaggle version history |
| 2026-11-30 | [`notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb`](notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb) (`metadata.papermill`); [records](experiments/2026-11-30_three_model_comparison/) | W&B [`u695bdp4`](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/u695bdp4), [`247y4wg1`](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/247y4wg1), [`sill396o`](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/sill396o); Kaggle version history |
| 2026-11-30 | final notebook, report, `src/`, tests, CI, docs, milestone reconstructions | Hugging Face Space commit `e1b8329` |

Entries below that cite local files (for example the 2026-11-01 and two-fold 2026-11-18 archives, or
`competition_audit.json`) refer to the author's local downloads; those files are **not in this repository**.
See also the [development timeline in the README](README.md#development-timeline).

---

## 1. Milestone Timeline Summary

| Milestone Window | Original Development / Execution Date | Retrospective Git Commit Date | Supporting Evidence & Artifacts |
|---|---|---|---|
| **Oct 2026:** Repo init & dataset exploration | `2026-10-20` (15:39–15:59 IST Git; 15:49–15:50 UTC Kaggle) | `2026-10-20` (init commits) & `2026-12-10` (notebook archive) | Commits `d901e7c`, `c29d752`, `1e6d4b0`; `notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb` (`37a7c5e`) |
| **Nov 1, 2026:** Starter/upgraded pipeline template | `2026-11-01` (`08:02–15:54 UTC` `papermill` header; re-executed `2026-11-18`) | Not committed separately | Local archive `dl-23f2004827-notebook-t32026 (1).ipynb` *(see disambiguation below)* |
| **Nov 18, 2026:** Baseline & extended 2-fold training | `2026-11-18` (`08:38–11:03 UTC` baseline; `11:20–18:46 UTC` 2-fold) | `2026-12-10` (baseline notebook + report summary) | `notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb` (`8f2ea9b`), `experiments/2026-11-18_unet_resnet34_baseline/summary.md`, local `dl-23f2004827-notebook-t32026 (2).ipynb`, Technical Report §6.2 |
| **Nov 21, 2026:** Full-data refit *(cross-project disambiguation)* | `2026-11-21` (`04:54–08:02 UTC`) | N/A (unrelated course competition) | Local `Final_Competition_Three_Model_Full_Data_Refit.ipynb` belongs to **Workspace Rental Price Tier Prediction**, not SurfaceGuard AI |
| **Nov 30, 2026:** Three-model comparison & W&B runs | `2026-11-30` (`13:19–17:20 UTC` / `18:49–22:50 IST`) | `2026-12-10` | `notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb` (`127f4d9`), `experiments/2026-11-30_three_model_comparison/` (`e37b1e4`), W&B `u695bdp4`, `247y4wg1`, `sill396o` |
| **Nov 30, 2026:** Consolidation, deployment, validation & CI | `2026-11-30` | `2026-11-30` | `DL-23f2004827-notebook-t32026-final.ipynb` (`26df18a`), `src/surfaceguard/`, `deployment/`, `reports/`, `tests/`, `.github/workflows/tests.yml` |

---

## 2. Detailed Milestone Evidence

### October 2026 — Repository Initialization & Dataset Exploration
- **Original Git Commits (Preserved Root History, `2026-10-20 +0530`):**
  - `d901e7c9e360fb59f26edf0c003d2bb02fdeea70` (`15:39:10 +0530`): `Initial commit` (`README.md`)
  - `c29d75215aaa9a9148ca8021ba81e3d3ba8dbe9b` (`15:56:55 +0530`): `Milestone 0: add repo structure and README` (`README.md`, `models/.gitkeep`, `notebooks/.gitkeep`, `reports/.gitkeep`, `src/.gitkeep`)
  - `1e6d4b034e18f599f656351286d232379a75f317` (`15:59:31 +0530`): `Milestone 0: add .gitignore`
- **Kaggle Execution Evidence (`2026-10-20`):**
  - `notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb`: `papermill` metadata records `start_time: 2026-10-20T15:49:50Z` to `15:50:05Z` (`21:19–21:20 IST`, duration `15.22 s`), confirming dataset mount at `/kaggle/input/competitions/industrial-surface-defect-detection` (`11,393` train / `3,000` test images).
  - Byte-for-byte SHA-256 (`ba06aed5...`) matches the local Kaggle download (`dl-23f2004827-notebook-t32026 (3).ipynb`).
  - Local starter drafts (`SurfaceGuard_AI_Kaggle_Notebook.ipynb`, `surfaceguard_pipeline.py`, `DL-notebook-t32026.ipynb`) carry local timestamps `2026-10-20 09:38–09:56 IST`.
- **Retrospective Git Commit:** `37a7c5eae09319700f0f8b62e36c6cd8a796f57c` (`2026-12-10 22:52:26 +0530`), also captured in retrospective branch `milestone-1` (`ff69f95`).

### November 1, 2026 — Starter Pipeline Development & Cross-Project Disambiguation
- **Evidence:** Local archive `dl-23f2004827-notebook-t32026 (1).ipynb` (32 cells, `# SurfaceGuard AI: Industrial Surface Anomaly Segmentation *(Upgraded Version)*`) carries top-level `papermill` timestamps `2026-11-01T08:02:24Z` to `2026-11-01T15:54:10Z` (`28,306.16 s`), while its saved cell execution metadata reflects a later `2026-11-18 22:33:46 IST` (`17:03–17:04 UTC`) session.
- **Cross-Project Correction:** Other `2026-11-01` notebooks in local downloads (`23f2004827-notebook-2026t3 (8).ipynb` and `(9).ipynb`, executed `2026-11-01T15:37–16:55 UTC`) belong to the separate `workstation-rental-price-tier-prediction` course project and are excluded from SurfaceGuard AI history.

### November 18, 2026 — Baseline & Extended Training
1. **Single-Model U-Net ResNet34 Baseline (`2026-11-18 08:38–11:03 UTC` / `14:08–16:33 IST`):**
   - **Evidence:** `notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb` (SHA-256 `48eac912...` matches local `dl-23f2004827-notebook-t32026.ipynb`) and `experiments/2026-11-18_unet_resnet34_baseline/summary.md`.
   - **Results:** 20 epochs (~42 min) on Tesla T4; cross-fitted surrogate `0.6079`, fg Dice `0.4645`, macro pixel F1 `0.3521`, but `0.000` Dice on rare `defect_a` and `defect_b` (217 and 63 missed positives). W&B disabled due to missing `WANDB_API_KEY`.
   - **Metadata Note:** Top-level `metadata.kaggle` records `isGpuEnabled: false` and `isInternetEnabled: false`, whereas Cell 1 output proves execution on `GPU 0: Tesla T4 | 15.6 GB` with live internet reachability.
   - **Retrospective Git Commit:** `8f2ea9b8bb14a0e3d8387a4bc77c6dc21c6e75f1` (`2026-12-10 22:52:26 +0530`) and retrospective branch `milestone-2` (`a70185d`).
2. **Extended Two-Fold U-Net ResNet34 (scSE, `2x` Input) Run (`2026-11-18 11:20–18:46 UTC` / `16:50 IST – Nov 19 00:15 IST`):**
   - **Evidence:** Local archive `dl-23f2004827-notebook-t32026 (2).ipynb` (`papermill` `2026-11-18T11:20:54Z`–`18:46:02Z`, `7h 25m 02s`), documented in the pre-execution report (Git history `31428ed` §6.2: `Two-fold U-Net (Version 6)`, Kaggle `0.68323`) and disambiguated in `reports/README.md` (`0.6838`, rank `491`, OOF `0.7313`).
   - **Details & Metadata Discrepancy:** Trained 2 folds x 22 epochs (`fold0` best ep 16, `fold1` best ep 17; pooled OOF proxy `0.7313`). W&B failed with `CommError`; its printed student metadata shows a different student's name and roll number (redacted here; the report's §6.2 is said to disclose this, not re-verified). Not committed in `notebooks/kaggle_runs/`.
   - **Dataset Audit Artifact:** Local `industrial_dataset/competition_audit.json` (`2026-11-18 11:46:25 IST`).

### November 21, 2026 — Full-Data Refit *(Cross-Project Correction)*
- **Evidence Inspected:** `Final_Competition_Three_Model_Full_Data_Refit.ipynb` (`papermill` `2026-11-21T04:54:16Z`–`08:02:23Z`, `11,287.7 s`) and `23f2004827-notebook-2026t3 (11..17).ipynb`.
- **Correction:** These November 21 notebooks belong to **`Workspace Rental Price Tier Prediction`** (`workstation-rental-price-tier-prediction`), a separate course project, **not SurfaceGuard AI**. No SurfaceGuard AI full-data refit experiment occurred on `2026-11-21`.

### November 30, 2026 — Three-Model Comparison & W&B Experiments
- **Original Execution Date:** `2026-11-30 13:19:28 UTC` to `17:20:52 UTC` (`18:49:31 IST` to `22:50:47 IST`, duration `4h 01m 23s` on Tesla T4).
- **Evidence:**
  - `notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb` (SHA-256 `7257bd55...` matches local `dl-23f2004827-notebook-t32026 (9).ipynb`).
  - Extracted records in `experiments/2026-11-30_three_model_comparison/` (`history.json`, `wandb_runs.json`, `model_comparison_holdout.csv`).
- **W&B Runs (`23f2004827-dl-genai-project/23f2004827-t32026`):**
  - `Unet_resnet34_up2`: [`u695bdp4`](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/u695bdp4) (8 epochs, holdout proxy `0.65036`, fg Dice `0.51545`)
  - `ScratchUNet_custom_up1`: [`247y4wg1`](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/247y4wg1) (5 epochs, holdout proxy `0.46661`, fg Dice `0.28580`)
  - `FPN_resnet18_up1`: [`sill396o`](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/sill396o) (3 epochs, holdout proxy `0.64058`, fg Dice `0.50837`)
- **Metadata & Artifact Notes:** `metadata.kaggle` lists `isGpuEnabled: false` alongside `accelerator: nvidiaTeslaT4`, whereas Cell 4 confirms `device: cuda | Tesla T4`. Earlier Nov 30 local drafts (`SurfaceGuard_V11_Format_Fixed.csv` at `13:27:03 IST`, `SurfaceGuard_Full_Run_Three_Models.ipynb` at `09:54 IST`) precede the `18:49 IST` comparison run.
- **Retrospective Git Commits:** `127f4d9ede56d6790bc3e0328c29de27ebc18a8b` and `e37b1e490b4b70600f3ac01392889463cbefcaf5` (`2026-12-10 22:52:26 +0530`), plus retrospective branch `milestone-3` (`a70e2c0`).

### Novemer 30, 2026 — Consolidation, Deployment, Validation & CI
- **Same-Day Artifact Creation (`2026-12-10`):**
  - **Consolidated Notebook:** `notebooks/DL-23f2004827-notebook-t32026-final.ipynb` (saved without outputs; local copies `15:15–18:44 IST`).
  - **Technical Report:** `reports/SurfaceGuard_AI_23f2004827_Report.pdf` (`19:51 IST`).
  - **Hugging Face Space (`YashRaj1812/SurfaceGuard-AI`):** Created `14:36:57 UTC` (`20:06 IST`), deployed commit `e1b8329` at `15:17:22 UTC` (`20:47 IST`) with single-fold `unet_r34_fold0.pt` & `params.json` (`oof_images: 2279`, `oof_tuned.score: 0.7433`, local `mtime` `20:37–20:44 IST`).
- **Git Commit Timeline (`2026-12-10 +0530`):**
  - `22:52:18 – 22:52:27` (`0b29ed4`..`23b1e35`): `.gitignore` update, `pyproject.toml`/`requirements.txt`, modular `src/surfaceguard/` package, RLE/metrics unit tests, archived Kaggle runs, extracted 2026-11-30 records, `deployment/` app, `models/README.md`, technical report, updated `README.md`.
  - `22:57:24 – 23:08:44` (`745cebb`..`6f33e20`): Training bugfixes (`OneCycleLR` short runs, comparison-only skip), regression tests, `validation.py` checks, GitHub Actions CI (`.github/workflows/tests.yml`), local Apple M1 CPU benchmark (`experiments/2026-12-10_inference_benchmark_cpu/`), and deployment smoke tests.
  - `23:10+` (`d1ae5fb`..`3ba556d`): Synced `deployment/app.py` with live Space, added `docs/` architecture/verification/audit/guide/reproducibility documentation, added retrospective milestone branches (`milestone-1`..`milestone-3`) and `src/train.py` / `src/inference.py` entry points.
  - `23:3x` (`53d38ba`..`08ee35d`): reconstructed milestone notebooks `notebooks/milestone-1..5.ipynb` on branches `milestone-1`..`milestone-5` (merged into `main`), five-milestone mapping (`docs/milestones/README.md`), this history document and the README development timeline. No commit was backdated.

## Addendum (2026-11-30): executed final notebook

The final consolidated notebook was executed on Kaggle on **2026-11-30, 10:39:58-18:52:33 UTC** (papermill
metadata; all cells completed, W&B runs `4t8d3093`, `fmnekz9v`, `qpbk232z`, `t2nob2x5`, `8mcodhtx`,
`mjkshe20`). The executed notebook replaced the unexecuted copy in commit `8723d85` (2026-12-11); its results
are in `experiments/2026-12-10_final_two_fold_run/`. No leaderboard score is printed by this run.

