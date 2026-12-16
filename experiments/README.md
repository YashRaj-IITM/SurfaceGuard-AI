# Experiment log

Every entry links to the executed Kaggle notebook it comes from. Values are copied or parsed from
the notebooks' saved outputs; nothing here was re-run or edited after the fact.

| Date (UTC, from cell metadata) | Notebook | What ran | Outcome |
|---|---|---|---|
| 2026-10-20 | [`2026-10-20_dataset_listing`](../notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb) | Kaggle starter cell listing the competition files | Dataset mounted at `/kaggle/input/competitions/industrial-surface-defect-detection` |
| 2026-11-18 | [`2026-11-18_unet_resnet34_baseline`](../notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb) | U-Net ResNet34, 20 epochs | Cross-fitted surrogate 0.6079; `defect_a`/`defect_b` never detected. [Summary](2026-11-18_unet_resnet34_baseline/summary.md) |
| 2026-11-30 | [`2026-11-30_three_model_comparison`](../notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb) | U-Net ResNet34 (scSE, 2x input), ScratchUNet, FPN ResNet18 on one shared split; 4 h 01 min on a Tesla T4 | Holdout proxy 0.6504 / 0.4666 / 0.6406; all three runs online in W&B. [Records](2026-11-30_three_model_comparison/) |
| 2026-11-30 | [`2026-12-10_inference_benchmark_cpu`](2026-12-10_inference_benchmark_cpu/) | `surfaceguard.benchmark` on the deployed `unet_r34_fold0.pt`, local Apple M1 CPU | 1,040 ms (no TTA) / 4,654 ms (4-view TTA) p50 per image; not a Kaggle run |
| 2026-11-30 | [`DL-23f2004827-notebook-t32026-final`](../notebooks/DL-23f2004827-notebook-t32026-final.ipynb) | Final consolidated run, 10:39-18:52 UTC on a Tesla T4: U-Net ResNet34 folds 0 and 1 (22 epochs each), ScratchUNet and FPN ResNet18 (10 epochs), 2-fold submission | Holdout 0.7430 / 0.5472 / 0.6936; pooled 2-fold OOF 0.7431 (tuned, optimistic); W&B [4t8d3093](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/4t8d3093), [fmnekz9v](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/fmnekz9v), [qpbk232z](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/qpbk232z), [t2nob2x5](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/t2nob2x5), [8mcodhtx](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/8mcodhtx), [mjkshe20](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/mjkshe20). [Records](2026-12-10_final_two_fold_run/) |

## 2026-11-30 records

Generated with

```bash
python scripts/extract_kaggle_run.py \
    notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb \
    experiments/2026-11-30_three_model_comparison
```

* `model_comparison_holdout.csv`: holdout metrics of the three models (1,140 holdout images, thresholds tuned on the 1,139 calibration images)
* `history.json`: per-epoch training loss and calibration metrics
* `wandb_runs.json`: W&B run IDs and URLs

Split (seed 42, fold 0 of 5): 9,114 train / 1,139 calibration / 1,140 holdout images.
Holdout scores are a local proxy (`0.7 Dice + 0.2 FP-area + 0.1 empty accuracy`), not Kaggle leaderboard scores.
