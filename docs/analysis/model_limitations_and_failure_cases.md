# Model Limitations and Failure-Case Analysis

**Scope:** Analysis grounded strictly in executed experiment logs (`experiments/2026-11-18_unet_resnet34_baseline/summary.md`, `experiments/2026-11-30_three_model_comparison/model_comparison_holdout.csv`), `params.json`, and `reports/SurfaceGuard_AI_23f2004827_Report.pdf`.

## Update from the executed final run (2026-11-30)

Sections 1-3 below analyse the earlier runs (2026-11-18 and 2026-11-30). The final run
(`experiments/2026-12-10_final_two_fold_run/`) trained longer (22 / 10 / 10 epochs) and improved every model on
the same kind of independent holdout (U-Net 0.7430, FPN 0.6936, ScratchUNet 0.5472). The rare-class failure
pattern persists: in the pooled 2-fold out-of-fold predictions, Dice is 0 on **30.9 %** of `defect_a` and
**34.9 %** of `defect_b` defective images, against 8.0 % and 8.2 % for `defect_c` and `defect_d`; `defect_c`
has the lowest empty accuracy (0.883), i.e. the most false positives. The tuned presence gates are 0 for every
class, so detection relies on the pixel threshold and the minimum **total** mask area only (no
connected-component filtering).

---

## 1. Quantitative Failure Breakdown by Class

### A. Extreme Class Imbalance & Rare-Class Collapse (2026-11-18 Baseline)

Across the 11,393 training images (45,572 image-class pairs), 48.4% of images contain no defect at all and 84.2% of image-class pairs are empty:

| Defect Class | Positive Images | Image Prevalence | Median Mask Area (px) | 2026-11-18 Baseline Dice | 2026-11-18 Missed Positives |
|---|---|---|---|---|---|
| `defect_a` | 1,081 | 9.49% | 472 | 0.000 | **217 / 217 (100% missed)** |
| `defect_b` | 313 | 2.75% | 620 | 0.000 | **63 / 63 (100% missed)** |
| `defect_c` | 4,100 | 35.99% | 2,313 | 0.558 | 129 / 818 (15.8% missed) |
| `defect_d` | 1,707 | 14.98% | 5,143 | 0.621 | 66 / 341 (19.4% missed) |

Without inverse-sqrt weighted sampling and the auxiliary presence head, standard BCE/Dice training collapsed completely on `defect_a` and `defect_b`.

### B. Persistent Localization Gap on Rare & Thin Defects (2026-11-30 Holdout, 1,140 Images)

Even after adding `WeightedRandomSampler`, Lovász loss (`0.5`), `2x` upscaling, and scSE attention (`Unet_resnet34_up2`, 8 epochs), rare-class pixel localization remains the primary bottleneck:

| Defect Class | U-Net Holdout Pixel F1 | U-Net Presence Recall | FPN Holdout Pixel F1 | Scratch Holdout Pixel F1 |
|---|---|---|---|---|
| `defect_a` | 0.4084 | 75.70% (24.30% missed) | 0.3484 | 0.0898 |
| `defect_b` | **0.3108** | 77.42% (22.58% missed) | **0.1550** | 0.0750 |
| `defect_c` | 0.6292 | 87.07% | 0.5826 | 0.1690 |
| `defect_d` | 0.5934 | 88.24% | **0.6390** | 0.1979 |

**Key failure pattern (`defect_b`):** U-Net achieves **77.42% presence recall** on `defect_b` yet only **0.3108 pixel F1**. The model frequently detects that `defect_b` exists in the strip but fails to trace exact pixel boundaries on small, low-contrast regions (median 620 px out of 102,400 px, i.e., ~0.6% of image area).

---

## 2. False Positives and Calibration Sensitivity

* **Empty-mask false positive rate:** On the 2026-11-30 holdout, `Unet_resnet34_up2` achieved `empty_accuracy = 0.90083`, meaning **9.92% of defect-free image-class pairs still received a non-empty predicted mask**. `FPN_resnet18_up1` had a higher false-positive rate (`14.65%`, `empty_accuracy = 0.85346`), and `ScratchUNet` emitted false positives on **23.76%** of negative pairs (`empty_accuracy = 0.76236`).
* **Low pixel thresholds risk overprediction under distribution shift:** In the tuned `params.json` (`unet_r34_fold0`, `oof_images=2279`), the pooled grid search selected very permissive pixel thresholds (`defect_a: 0.20`, `defect_b: 0.125`, `defect_c: 0.35`, `defect_d: 0.30`) and `cls_thr = 0.0` for `defect_a`, `defect_c`, and `defect_d` (effectively disabling the presence gate for 3 of 4 classes). As documented in Technical Report §6.3 (Figure 4), predicted test prevalence for `defect_a`, `defect_b`, and `defect_d` exceeded training prevalence, indicating either overprediction or train-test distribution shift.
* **Metric inflation from background dominance:** Holdout pixel accuracy (`99.27%` for U-Net) is heavily inflated because 84.2% of training pairs are empty and positive masks cover a small fraction of the `128 x 800` strip; macro pixel F1 (`0.4854`) and foreground Dice (`0.5154`) reflect true segmentation difficulty.

---

## 3. Experimental & Evaluation Limitations

1. **Confounded three-model comparison:** In the 2026-11-30 run, the three models differed simultaneously in input resolution (`up=2` vs `up=1`), initialization (ImageNet vs random), parameter count (`24.55M` vs `13.04M` vs `0.49M`), and epochs completed under the Kaggle time budget (`8` vs `5` vs `3`). Therefore, the comparison measures overall pipeline configurations rather than isolating pretraining or architecture in isolation.
2. **Local proxy vs. official Kaggle evaluator:** `src/surfaceguard/metrics.py` implements `S = 0.70 * fg_dice + 0.20 * fp_area_score + 0.10 * empty_acc`, where the false-positive area formula is a local proxy because the competition's exact false-positive penalty formula was not published. This gap explains why higher local proxy scores (`0.7313` two-fold OOF; `0.6504` holdout) translate to different absolute Kaggle leaderboard scores (`0.68323` two-fold submission; `0.57971` single-fold version 13). These leaderboard values and the `0.7313` two-fold OOF score are taken from the technical report §6.2 (Kaggle submission history); no notebook in this repository prints them.
3. **In-sample OOF optimism:** When `make_submission` tunes the 1,800-combination grid (`THRS x MIN_AREAS x CLS_THRS`) directly on pooled OOF predictions (`oof_unet_r34_fold0`, 2,279 images -> `0.7433` tuned score in `params.json`), the reported `oof_tuned` metrics are optimistic and not an unbiased generalization estimate.
4. **Fixed strip aspect ratio (`128 x 800`):** Both training and `deployment/app.py` standardize inputs to `128 x 800` (`cv2.INTER_AREA` resize if different). Arbitrary aspect-ratio photos or cropped mobile images will suffer geometric distortion and grayscale intensity shift relative to the `(mean=0.449, std=0.226)` training distribution.
5. **No connected-component filtering or tiled high-res inference:** Post-processing (`inference.py`, `app.py`) enforces total predicted area `>= min_area`, not per-component area filtering, allowing scattered low-confidence fragments to sum above `min_area` and survive.

---

## 4. Recommended Mitigations (Future Iterations)

* Enforce nested or cross-fitted threshold calibration (`cal_pos` -> `hold_pos`) instead of in-sample OOF tuning for deployment `params.json`.
* Replace total-area thresholding with connected-component filtering (`cv2.connectedComponentsWithStats`) to remove tiny isolated noise speckles while preserving thin defects.
* Run equal-epoch / equal-resolution ablation (`up=2` on FPN ResNet18 and `FPN + U-Net` ensemble, since FPN beat U-Net on `defect_d`).
* Add a minimum `cls_thr > 0` constraint during grid search or calibrate temperature scaling on the presence head to curb test-set overprediction on `defect_a` / `defect_b`.
