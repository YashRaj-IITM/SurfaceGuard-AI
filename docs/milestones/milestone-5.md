# milestone-5 (retrospective snapshot)

> **This branch was created on 2026-12-10 (UTC)**, built on `milestone-4`. It did not exist during development.
> Commit dates are the real snapshot dates.

No separate executed notebook or report exists for this milestone. The relevant genuine evidence is the
2026-11-30 Kaggle run already on `milestone-3` (per-class threshold / min-area / presence-gate tuning and 4-view TTA in its outputs).

## Reconstructed milestone notebook (added 2026-12-10)

[`notebooks/milestone-5.ipynb`](../../notebooks/milestone-5.ipynb) is a **retrospective reconstruction** built on 2026-12-10 from
verbatim cells of the final consolidated notebook, plus a few cells marked `added-2026-12-10`. It was not
executed and is not the original milestone submission. Requirement coverage is in
[`docs/milestones/README.md`](README.md) on `main`.

## Evidence from the executed final notebook (Kaggle run of 2026-12-10)

The final notebook was executed on Kaggle on 2026-12-10 (10:39-18:52 UTC, all cells completed). Its saved
outputs are evidence for this milestone; they are **not** copied into the reconstructed milestone notebook,
which stays unexecuted. Links resolve on `main`.

* Two-fold U-Net ensemble with 4-view TTA (W&B fold 1 [fmnekz9v](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/fmnekz9v), submission [mjkshe20](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/mjkshe20)).
* Final post-processing: thresholds 0.20 / 0.10 / 0.30 / 0.30, minimum **total** mask areas 50 / 100 / 100 / 100 px, presence gates 0 ([`submissions_oof.json`](../../experiments/2026-12-10_final_two_fold_run/submissions_oof.json)). Area filtering is on total class area, not connected components.
* Pooled OOF (4,558 images): score 0.7431, Dice 0.63965, FP 0.99938, empty 0.95434, macro pixel F1 0.63794, macro presence F1 0.74779, pixel accuracy 0.99598; tuned on the same images, so optimistic. [OOF chart](../../experiments/2026-12-10_final_two_fold_run/figures/27_oof_analysis_1.png), [per class](../../experiments/2026-12-10_final_two_fold_run/oof_per_class_2model.csv).
