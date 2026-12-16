# milestone-4 (retrospective snapshot)

> **This branch was created on 2026-12-10 (UTC)**, built on `milestone-3`. It did not exist during development.
> Commit dates are the real snapshot dates.

No separate executed notebook or report exists for this milestone. The relevant genuine evidence is the
2026-11-30 Kaggle run already on `milestone-3` (per-epoch history, EMA / AMP / OneCycle training of all three models).

## Reconstructed milestone notebook (added 2026-12-10)

[`notebooks/milestone-4.ipynb`](../../notebooks/milestone-4.ipynb) is a **retrospective reconstruction** built on 2026-12-10 from
verbatim cells of the final consolidated notebook, plus a few cells marked `added-2026-12-10`. It was not
executed and is not the original milestone submission. Requirement coverage is in
[`docs/milestones/README.md`](README.md) on `main`.

## Evidence from the executed final notebook (Kaggle run of 2026-12-10)

The final notebook was executed on Kaggle on 2026-12-10 (10:39-18:52 UTC, all cells completed). Its saved
outputs are evidence for this milestone; they are **not** copied into the reconstructed milestone notebook,
which stays unexecuted. Links resolve on `main`.

* Training curves for all four runs: [chart](../../experiments/2026-12-10_final_two_fold_run/figures/23_training_curves_1.png), [`epoch_history.csv`](../../experiments/2026-12-10_final_two_fold_run/epoch_history.csv), [`training_summary.csv`](../../experiments/2026-12-10_final_two_fold_run/training_summary.csv). Both U-Net folds levelled off after ~15 epochs (best calibration score 0.7280 at epoch 22 for fold 0, 0.7321 at epoch 20 for fold 1).
* Error analysis: Dice = 0 on 30.9 % / 34.9 % / 8.0 % / 8.2 % of defective images for defect_a-d ([`oof_dice_zero_rate_pct.json`](../../experiments/2026-12-10_final_two_fold_run/oof_dice_zero_rate_pct.json)); example strips are in section 14 of the executed notebook.
