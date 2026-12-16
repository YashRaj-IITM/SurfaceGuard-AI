---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
python_version: "3.12.12"
pinned: false
---

# SurfaceGuard AI: Industrial Surface Defect Segmentation

Upload a grayscale surface image (128 × 800 px) and the app marks four defect types
(`defect_a` to `defect_d`) pixel by pixel, with a per-class table and the RLE masks in
competition format.

**Model:** U-Net with an ImageNet-pretrained ResNet34 encoder and scSE attention, two
cross-validation folds ensembled, per-class thresholds tuned on out-of-fold data,
optional 4-view flip test-time augmentation.

**Files the Space needs:** `app.py`, `requirements.txt`, `params.json`,
`unet_r34_fold0.pt`, `unet_r34_fold1.pt` (from the training notebook's output),
and optionally an `examples/` folder with a few `.jpg` images.

Project by Yash Raj (23f2004827), IIT Madras BS, Deep Learning & GenAI Project.

For ZeroGPU, the inference callback requests a GPU with `@spaces.GPU`. Upload `params_1model.json` for calibrated single-fold inference and `params_2model.json` for the ensemble, if available. A valid fold-0 checkpoint with matching calibration can be used before the second fold is available.
