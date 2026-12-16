# 2026-11-30: final run of the consolidated notebook (Kaggle, Tesla T4, 8 h 12 min)

Source: [`notebooks/DL-23f2004827-notebook-t32026-final.ipynb`](../../notebooks/DL-23f2004827-notebook-t32026-final.ipynb),
executed on Kaggle 2026-11-30 10:39:58 to 18:52:33 UTC (papermill metadata), all cells completed, no errors.
Every file here was parsed from its saved outputs by
[`scripts/extract_final_run.py`](../../scripts/extract_final_run.py); nothing was recomputed.

## Independent holdout comparison (1,140 fold-0 images, post-processing tuned on the 1,139 calibration images)

| Model | Epochs | Score | Foreground Dice | Macro pixel F1 | Pixel acc. | Macro presence F1 | Presence acc. | Train time | W&B |
|---|---|---|---|---|---|---|---|---|---|
| U-Net ResNet34 (pretrained, scSE, 2x) | 22 | **0.7430** | **0.6404** | **0.6439** | **0.9961** | **0.7206** | **0.9375** | 222.9 min | [4t8d3093](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/4t8d3093) |
| ScratchUNet (from scratch) | 10 | 0.5472 | 0.3828 | 0.2536 | 0.9817 | 0.5085 | 0.8237 | 18.7 min | [qpbk232z](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/qpbk232z) |
| FPN ResNet18 (pretrained) | 10 | 0.6936 | 0.5715 | 0.5801 | 0.9955 | 0.6885 | 0.9228 | 14.7 min | [t2nob2x5](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/t2nob2x5) |

Comparison table logged to W&B run [8mcodhtx](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/8mcodhtx). Files: `holdout_comparison.csv`, figures `25_*`.

## Two-fold U-Net ensemble used for the submission

Folds 0 and 1 (fold 1: 22 epochs, 221.6 min, W&B [fmnekz9v](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/fmnekz9v)); submission run [mjkshe20](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/mjkshe20).
Post-processing tuned on the pooled out-of-fold predictions of both folds (4,558 images, objective `pooled`):

| | defect_a | defect_b | defect_c | defect_d |
|---|---|---|---|---|
| pixel threshold `thr` | 0.20 | 0.10 | 0.30 | 0.30 |
| minimum total mask area `min_area` | 50 | 100 | 100 | 100 |
| presence gate `cls_thr` | 0 | 0 | 0 | 0 |

Pooled OOF metrics (W&B summary of mjkshe20): score **0.7431**, foreground Dice 0.63965, false-positive score 0.99938,
empty accuracy 0.95434, macro pixel F1 0.63794, macro presence F1 0.74779, pixel accuracy 0.99598.
**These are tuned on the same images they are measured on, so they are optimistic**; the independent estimate is
the holdout table above. Per-class OOF results and the share of defective images with Dice = 0
(defect_a 30.9 %, defect_b 34.9 %, defect_c 8.0 %, defect_d 8.2 %) are in `oof_per_class_2model.csv` and
`oof_dice_zero_rate_pct.json`. With all presence gates at 0, `min_area` and `thr` alone decide detection.

A single-fold submission was also written during the run (W&B [czegywsf](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/czegywsf)); its parameters are in
`submissions_oof.json`. Environment run: [2fgp84ga](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/2fgp84ga).

**No Kaggle leaderboard score is printed by this notebook.** Earlier leaderboard scores in the technical report belong
to earlier submissions and are not attributed to this run's checkpoints.

## Files

* `epoch_history.csv`: 64 rows, per-epoch train loss and calibration metrics for all four runs
* `training_summary.csv`: best epoch / score / minutes per run
* `holdout_comparison.csv`, `oof_per_class_2model.csv`, `oof_dice_zero_rate_pct.json`, `submissions_oof.json`
* `wandb_runs.json`: all eight W&B runs of the notebook
* `run_summary.txt`: the notebook's closing summary
* `figures/`: charts saved by the notebook (EDA balance and co-occurrence, training curves, holdout comparison,
  OOF analysis, train vs test defect frequency). Figures that show competition images (sample strips, error-analysis
  and test-prediction strips) are only inside the notebook.
