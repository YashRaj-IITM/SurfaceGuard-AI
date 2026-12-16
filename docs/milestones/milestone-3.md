# milestone-3: three-model comparison with W&B tracking (retrospective snapshot)
> **This branch is a retrospective snapshot, created on 2026-12-10 (UTC)**, built on `milestone-2`. It was not used
> during development. Commit dates are the real snapshot dates; artifact dates come from the files.

| Artifact | Evidence of date | Contents |
|---|---|---|
| `notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb` | Kaggle papermill metadata: 2026-11-30 13:19 to 17:20 UTC (4 h 01 min, Tesla T4) | U-Net ResNet34 (scSE, 2x input), ScratchUNet, FPN ResNet18 on one shared split |
| `experiments/2026-11-30_three_model_comparison/model_comparison_holdout.csv` | parsed from that notebook's outputs | holdout proxy 0.6504 / 0.4666 / 0.6406 on 1,140 images |
| `experiments/2026-11-30_three_model_comparison/history.json` | parsed from that notebook's outputs | per-epoch loss and calibration metrics |
| `experiments/2026-11-30_three_model_comparison/wandb_runs.json` | run IDs printed by that notebook | W&B runs `u695bdp4`, `247y4wg1`, `sill396o` |

All files are identical to the copies on `main`. The extraction script, the modular `src/` package and the
technical report were written later and live on `main` only. No separate milestone-3 report exists.

## Reconstructed milestone notebook (added 2026-12-10)

[`notebooks/milestone-3.ipynb`](../../notebooks/milestone-3.ipynb) is a **retrospective reconstruction** built on 2026-12-10 from
verbatim cells of the final consolidated notebook, plus a few cells marked `added-2026-12-10`. It was not
executed and is not the original milestone submission. Requirement coverage is in
[`docs/milestones/README.md`](README.md) on `main`.

## Evidence from the executed final notebook (Kaggle run of 2026-12-10)

The final notebook was executed on Kaggle on 2026-12-10 (10:39-18:52 UTC, all cells completed). Its saved
outputs are evidence for this milestone; they are **not** copied into the reconstructed milestone notebook,
which stays unexecuted. Links resolve on `main`.

* Final three-model comparison on the independent 1,140-image holdout ([table](../../experiments/2026-12-10_final_two_fold_run/holdout_comparison.csv), [chart](../../experiments/2026-12-10_final_two_fold_run/figures/25_holdout_comparison_1.png)): U-Net ResNet34 0.7430, FPN ResNet18 0.6936, ScratchUNet 0.5472.
* W&B: U-Net fold 0 [4t8d3093](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/4t8d3093), ScratchUNet [qpbk232z](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/qpbk232z), FPN ResNet18 [t2nob2x5](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/t2nob2x5), comparison table [8mcodhtx](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/8mcodhtx).
