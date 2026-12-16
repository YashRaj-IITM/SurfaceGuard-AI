# milestone-1: repository setup and competition data access (retrospective snapshot)

> **This branch is a retrospective snapshot, created on 2026-12-10 (UTC).** It was not used during development:
> the project was developed on Kaggle and committed to `main` afterwards. The branch exists so that the
> milestone structure required by the course guidelines can be inspected. Commit dates on this branch are
> the real dates of the snapshot commits; the artifact dates below come from the files themselves.

Base: `1e6d4b0` (2026-10-20 15:59 IST, "Milestone 0: add .gitignore"), the original repository structure.

| Artifact | Evidence of date | Contents |
|---|---|---|
| `notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb` | Kaggle papermill metadata: run on 2026-10-20 (~15:49 UTC) | lists the competition files at `/kaggle/input/competitions/industrial-surface-defect-detection`, reads `sample_submission.csv` (12,000 rows) and writes a dummy submission |

The notebook is a byte-for-byte copy of the Kaggle download (identical to the copy on `main`).
No milestone-1 report exists for this project, so none is included.

## Reconstructed milestone notebook (added 2026-12-10)

[`notebooks/milestone-1.ipynb`](../../notebooks/milestone-1.ipynb) is a **retrospective reconstruction** built on 2026-12-10 from
verbatim cells of the final consolidated notebook, plus a few cells marked `added-2026-12-10`. It was not
executed and is not the original milestone submission. Requirement coverage is in
[`docs/milestones/README.md`](README.md) on `main`.

## Evidence from the executed final notebook (Kaggle run of 2026-12-10)

The final notebook was executed on Kaggle on 2026-12-10 (10:39-18:52 UTC, all cells completed). Its saved
outputs are evidence for this milestone; they are **not** copied into the reconstructed milestone notebook,
which stays unexecuted. Links resolve on `main`.

* EDA outputs in [the executed notebook](../../notebooks/DL-23f2004827-notebook-t32026-final.ipynb) (sections 2-4): 11,393 train / 3,000 test images, defect frequency (a 9.5 %, b 2.7 %, c 36.0 %, d 15.0 %; 48.4 % defect-free), mask-area percentiles, co-occurrence matrix.
* Charts: [class balance and mask areas](../../experiments/2026-12-10_final_two_fold_run/figures/09_eda_1.png), [co-occurrence](../../experiments/2026-12-10_final_two_fold_run/figures/09_eda_2.png).
* Splits: 5 folds of 9,114-9,115 / 2,278-2,279 images; fold-0 validation split 1,139 calibration / 1,140 holdout.
