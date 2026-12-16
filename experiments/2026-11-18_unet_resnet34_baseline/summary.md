# 2026-11-18: U-Net ResNet34 baseline (single model)

Source notebook: [`notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb`](../../notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb)
(executed on Kaggle, cells timestamped 2026-11-18 08:38 to 11:03 UTC). All values below are copied from its saved outputs.

Configuration: `smp` U-Net, ImageNet ResNet34 encoder (24.4 M parameters), 20 epochs (~42 min), TTA on,
only this one model was trained in the run (`RUN_MODELS = ["smp_unet_resnet34"]`).

| Metric (validation fold, tuned thresholds) | Value |
|---|---|
| Cross-fitted surrogate score | 0.6079 |
| In-sample tuned surrogate score | 0.6098 |
| Foreground Dice (positive pairs) | 0.4645 |
| False-positive rate | 0.0357 |
| Presence accuracy | 0.9178 |
| Macro presence F1 | 0.4016 |
| Macro pixel F1 | 0.3521 |

| Class | Dice | Presence F1 |
|---|---|---|
| defect_a | 0.000 | 0.000 |
| defect_b | 0.000 | 0.000 |
| defect_c | 0.558 | 0.806 |
| defect_d | 0.621 | 0.801 |

Error analysis printed by the notebook: all 217 `defect_a` and all 63 `defect_b` positives were missed.
This motivated class-aware sampling, the auxiliary presence head and per-class post-processing in
the 2026-11-30 run.

W&B: the notebook's evidence cell reports **no W&B run URL** for this model (`{'smp_unet_resnet34': None}`).
A valid `submission.csv` (12,000 rows, 1,903 non-empty masks) was written; no leaderboard score is recorded in the notebook.
