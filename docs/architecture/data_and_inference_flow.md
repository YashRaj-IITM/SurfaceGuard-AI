# End-to-End Data Processing and Inference Flow

**Source modules:** `src/surfaceguard/data.py`, `models.py`, `metrics.py`, `train.py`, `inference.py`, `rle.py`, `deployment/app.py`

---

## 1. Data Discovery, Splitting, and Training Pipeline

```mermaid
flowchart TB
    subgraph INPUT["Competition Dataset Discovery (data.discover)"]
        RAW["train/ (11,393 .jpg) + test/ (3,000 .jpg)<br/>train.csv (45,572 rows) + sample_submission.csv (12,000 rows)"]
        DETECT["Verify Image Size (128x800), Grayscale Mode (max ch diff <= 3)<br/>Detect RLE Offset (1-based, column-major order)"]
        RAW --> DETECT
    end

    subgraph SPLIT["Stratified 5-Fold Split (seed=42, data.make_splits)"]
        STRAT["Stratify on 4-bit Defect Co-occurrence Pattern<br/>Rare combos (<5 samples) grouped into 'rare'"]
        F0["Fold 0 Validation (2,279 images)<br/>Split 50/50 stratified on any-defect presence"]
        TRAINSET["Fold-0 Train: 9,114 images<br/>(other folds: ~9,114 train / ~2,279 val)"]
        CAL["Calibration Half: 1,139 images<br/>Checkpoint selection & comparison tuning"]
        HOLD["Holdout Half: 1,140 images<br/>Untouched 3-model evaluation"]
        STRAT --> TRAINSET
        STRAT --> F0
        F0 --> CAL
        F0 --> HOLD
    end

    DETECT --> STRAT

    subgraph AUG["Training DataLoader (SegDS + WeightedRandomSampler)"]
        SAMP["Sample Weight = 1 + sum(normalized 1/sqrt(freq_c))<br/>Boosts rare defect_b (2.75%) and defect_a (9.49%)"]
        PIPE["Read Grayscale -> RLE Decode 4x128x800 Mask<br/>Random Crop (w<=800), H-Flip, V-Flip<br/>Brightness/Contrast, Gaussian Noise, 3x3 Blur"]
        NORM["Normalize: (x/255.0 - 0.449) / 0.226<br/>Target: 4x128x800 mask + 4 presence labels"]
        SAMP --> PIPE --> NORM
    end

    TRAINSET --> SAMP

    subgraph TRAIN["Training & Optimization (train.train_job)"]
        FWD["AMP Autocast Forward (net_forward)<br/>Optional 2x Upscale + Reflect Pad"]
        LOSS["SegLoss = BCE(seg) + Dice(seg) + 0.5*Lovasz(seg) + 0.3*BCE(cls)"]
        OPT["AdamW (enc 3e-4, dec 9e-4; scratch 6e-4)<br/>OneCycleLR + Grad Clip 5.0 + EMA (decay 0.998)"]
        VAL["Evaluate EMA Weights on Calibration / Val<br/>1,800-grid Search per Class (20 thr x 10 min_area x 9 cls_thr)"]
        SAVE["Save Best Checkpoint (.pt) + Post-Training TTA OOF (oof_*.npz)"]
        FWD --> LOSS --> OPT --> VAL --> SAVE
    end

    NORM --> FWD
    CAL --> VAL
```

---

## 2. Calibration, Batch Test Inference, and Submission Generation

```mermaid
flowchart LR
    OOF["Pooled OOF Stats<br/>oof_unet_r34_fold0.npz (+ fold1)"] --> TUNE["metrics.tune()<br/>Compare tune_per_class vs tune_pooled<br/>20 thr x 10 min_area x 9 cls_thr"]
    TUNE --> PARAMS["Save params.json / params_1model.json / params_2model.json<br/>Per-class thr, min_area, cls_thr"]

    TEST["TestDS (3,000 .jpg)<br/>Normalize (0.449, 0.226)"] --> TTA["4-View Flip TTA x Fold Models<br/>[None, W-flip, H-flip, HW-flip]<br/>Restore orientation & average sigmoid probs"]
    CKPT["Load EMA Checkpoints (.pt)<br/>weights_only=True"] --> TTA
    PARAMS --> POST
    TTA --> POST["Post-Processing per Class<br/>mask = probs[c] > thr<br/>Keep iff cls[c] >= cls_thr AND area >= min_area"]
    POST --> RLE["Column-Major 1-Based RLE Encode<br/>Empty mask -> single space ' '"]
    RLE --> VALSUB["save_submission()<br/>Check 12,000 rows, exact ID order,<br/>validate_submission(), atomic write + SHA-256"]
```

---

## 3. Live Hugging Face Space Inference Flow (`deployment/app.py`)

```mermaid
flowchart TB
    UI["User Upload (Gradio Web UI or /gradio_api/call/v2/segment)"] --> PREP["prepare(image)<br/>Convert RGB/RGBA to Grayscale<br/>Resize non-128x800 via cv2.INTER_AREA"]
    PREP --> TENS["Standardize (x/255.0 - 0.449) / 0.226<br/>Shape: 1 x 1 x 128 x 800"]
    TENS --> GPU["@spaces.GPU(duration=60) ZeroGPU Worker"]
    GPU --> SEL["Select Models & Calibration<br/>1-fold -> SINGLE_PARAMS / params_1model.json<br/>2-fold -> PARAMS / params_2model.json"]
    SEL --> INF["predict_probs(): 1 or 2 models x (4 TTA views or 1 view)<br/>Unflip & average mask + presence probabilities"]
    INF --> GATE["Per-Class Gate (thr, min_area, cls_thr)"]
    GATE --> OUT1["Color RGB Overlay (55% class color + 45% grayscale)"]
    GATE --> OUT2["Summary Markdown (detected classes, views, latency, device)"]
    GATE --> OUT3["Per-Class Dataframe (detected, area px/%, presence/max prob)"]
    GATE --> OUT4["Competition RLE JSON (empty string '' when absent in Space UI)"]
```

> **Note on empty-mask representation:** Batch CSV submissions (`src/surfaceguard/rle.py`) encode absent masks as a single space `" "` to prevent pandas/CSV blank-field `NaN` parsing issues, whereas the Gradio Space JSON inspector (`deployment/app.py` line 170) returns `""` for absent classes.
