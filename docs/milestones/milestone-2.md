# milestone-2: U-Net ResNet34 baseline (retrospective snapshot)

> **This branch is a retrospective snapshot, created on 2026-12-10**, built on `milestone-1`. It was not used
> during development. Commit dates are the real snapshot dates; artifact dates come from the files.

| Artifact | Evidence of date | Contents |
|---|---|---|
| `notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb` | cell execution timestamps 2026-11-18 08:38 to 11:03 UTC | single U-Net ResNet34 (ImageNet), 20 epochs; cross-fitted surrogate 0.6079; `defect_a` / `defect_b` never detected |
| `experiments/2026-11-18_unet_resnet34_baseline/summary.md` | values copied from that notebook's saved outputs | metrics, per-class table, error analysis |

Both files are identical to the copies on `main`. No W&B run was recorded for this notebook, and no
milestone-2 report exists, so none is included.

## Reconstructed milestone notebook (added 2026-12-10)

[`notebooks/milestone-2.ipynb`](../../notebooks/milestone-2.ipynb) is a **retrospective reconstruction** built on 2026-12-10 from
verbatim cells of the final consolidated notebook, plus a few cells marked `added-2026-12-10`. It was not
executed and is not the original milestone submission. Requirement coverage is in
[`docs/milestones/README.md`](README.md) on `main`.

## Evidence from the executed final notebook (Kaggle run of 2026-12-10)

The final notebook was executed on Kaggle on 2026-12-10 (10:39-18:52 UTC, all cells completed). Its saved
outputs are evidence for this milestone; they are **not** copied into the reconstructed milestone notebook,
which stays unexecuted. Links resolve on `main`.

* Training and a single-model submission completed in the executed run: fold-0 U-Net, 22 epochs, then `submission.csv` from 1 model x 4 views (W&B [czegywsf](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/czegywsf)).
* Per-epoch training log: [`epoch_history.csv`](../../experiments/2026-12-10_final_two_fold_run/epoch_history.csv). Note: the reconstructed milestone-2 notebook trains the ScratchUNet as its baseline; the executed run's first submission used the pretrained U-Net.
