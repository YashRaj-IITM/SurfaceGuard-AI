# SurfaceGuard AI — Illustrated Deployment User Guide

**Live Space:** https://huggingface.co/spaces/YashRaj1812/SurfaceGuard-AI  

> **Note (2026-12-16).** The layout sketch in section 1 shows the original interface. The values in it (for example
> `1.24 s on CUDA`, `1842` px) are illustrative, not measurements. The live Space has run the 2-fold ensemble since
> commit `2344ea2` (2026-12-10 20:26 UTC), so the single-fold remarks below are historical.
>
> **Note (2026-12-16, interface).** `deployment/app.py` in this repository now contains the inspection-workstation
> interface described in the README's Deployment section (aligned source/prediction strips, overlay / mask-only /
> original views, union area, measured time, synthetic illustrative examples). The API in section 3 is unchanged.
> Sections 1–2 describe the earlier interface and are kept as a record of it.

**Application source:** `deployment/app.py` (Gradio `6.33.0`, Python `3.12.12`, Hugging Face ZeroGPU `zero-a10g`)

---

## 1. Interface Layout & Visual Map

```text
+---------------------------------------------------------------------------------------------------+
|  # SurfaceGuard AI: Industrial Surface Defect Segmentation                                        |
|  Model: U-Net (ResNet34 + scSE), OOF-calibrated thresholds, optional 4-view flip TTA              |
|  Colours: [defect_a #e41a1c]  [defect_b #377eb8]  [defect_c #4daf4a]  [defect_d #ff7f00]          |
|  Status: Loaded 1 trained checkpoint(s). Keep test-time augmentation enabled.                     |
+------------------------------------+--------------------------------------------------------------+
|  LEFT COLUMN (Controls)            |  RIGHT COLUMN (Outputs)                                      |
|                                    |                                                              |
|  +------------------------------+  |  +--------------------------------------------------------+  |
|  | Surface image                |  |  | Predicted defect masks (RGB overlay)                   |  |
|  | (grayscale, 128 x 800 rec.)  |  |  | [ 55% defect color + 45% grayscale strip ]             |  |
|  +------------------------------+  |  +--------------------------------------------------------+  |
|                                    |                                                              |
|  [x] Test-time augmentation        |  **Result:** defect_c. Inference: 1 model(s) x 4 view(s)    |
|      (4 views; calibrated default) |  = 4 forward passes in 1.24 s on CUDA.                       |
|                                    |                                                              |
|  [ ] Use both fold models          |  Per-class result (Dataframe)                                |
|      (active when >=2 folds loaded)|  | defect   | detected | area(px) | area(%) | pres. | max |  |
|                                    |  | defect_a | no       | 0        | 0.0     | ...   | ... |  |
|  [ Detect defects ] (Primary)      |  | defect_c | yes      | 1842     | 1.80    | ...   | ... |  |
|                                    |                                                              |
|                                    |  > RLE output (competition format) [Accordion]               |
|                                    |    {"defect_a": "", "defect_b": "", "defect_c": "...", ...}  |
+------------------------------------+--------------------------------------------------------------+
```

### Defect Overlay Color Legend

| Defect Class | Overlay RGB | Hex Color | Visual Appearance |
|---|---|---|---|
| `defect_a` | `(228, 26, 28)` | `#e41a1c` | Crimson Red |
| `defect_b` | `(55, 126, 184)` | `#377eb8` | Steel Blue |
| `defect_c` | `(77, 175, 74)` | `#4daf4a` | Leaf Green |
| `defect_d` | `(255, 127, 0)` | `#ff7f00` | Bright Orange |

Overlay blending formula (`deployment/app.py` line 127): `0.45 * grayscale_rgb + 0.55 * defect_color`.

---

## 2. Step-by-Step Interactive Workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as Gradio Web UI
    participant Prep as prepare()
    participant GPU as "@spaces.GPU (ZeroGPU)"
    participant Post as Per-Class Gate & RLE

    User->>UI: 1. Upload strip image (.jpg / .png)
    User->>UI: 2. Configure TTA (default ON) & Ensemble
    User->>UI: 3. Click "Detect defects"
    UI->>Prep: Convert RGB->Grayscale; resize if != 128x800
    Prep->>GPU: Normalized 1x1x128x800 tensor
    GPU->>GPU: Run 1 or 2 folds x (4 TTA flips or 1 view)
    GPU->>Post: Average mask probs (4x128x800) & presence probs (4)
    Post->>UI: Return RGB overlay, summary, table, and RLE JSON
```

1. **Upload an image:** Drop or select a strip image (recommended: `128 x 800` grayscale `.jpg`).
   * Color images are automatically converted to grayscale (`cv2.COLOR_RGB2GRAY`).
   * Non-`128 x 800` images are resized via `cv2.INTER_AREA` and flagged in the summary banner (`Input WxH was resized to 800x128, the training size.`).
2. **Keep Test-Time Augmentation (TTA) enabled (recommended):** Evaluates 4 views (original, horizontal flip, vertical flip, both flips). Calibration thresholds in `params.json` were tuned with 4-view TTA enabled.
3. **Ensemble toggle (`Use both fold models`):** Automatically enabled when both `unet_r34_fold0.pt` and `unet_r34_fold1.pt` plus `params_2model.json` and `params_1model.json` are present. On the current single-fold Space (`unet_r34_fold0.pt` only), this checkbox is unchecked and non-interactive.
4. **Inspect results:**
   * **Predicted defect masks:** Highlighted regions on the grayscale strip.
   * **Per-class result table:** Shows `detected` (`yes`/`no`), `area (px)`, `area (%)`, `presence prob.`, and `max pixel prob.`. Note that `area (px)` is reported as `0` when the class fails either `presence >= cls_thr` or `area >= min_area`.
   * **RLE output accordion:** Expand to copy 1-based column-major RLE strings for each defect class.

---

## 3. Programmatic API Usage

### Option A: Python (`gradio_client`)

```python
import os
from gradio_client import Client, handle_file

# Optional HF_TOKEN avoids anonymous ZeroGPU quota limits
client = Client("YashRaj1812/SurfaceGuard-AI", hf_token=os.environ.get("HF_TOKEN"))
overlay_info, summary_md, table_dict, rle_json = client.predict(
    image=handle_file("path/to/strip_128x800.jpg"),
    use_tta=True,
    use_both_folds=False,
    api_name="/segment",
)
print(summary_md)
print(rle_json)
```

### Option B: HTTP / `curl` (2-Step Upload + SSE Stream)

```bash
BASE="https://yashraj1812-surfaceguard-ai.hf.space"

# 1. Upload image (include -H "X-HF-Authorization: Bearer $HF_TOKEN" for personal ZeroGPU quota)
UPLOAD_JSON=$(curl -sS -X POST "$BASE/gradio_api/upload" -F "files=@strip.jpg")
FILE_PATH=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])[0])" "$UPLOAD_JSON")

# 2. Enqueue segmentation job
CALL_JSON=$(curl -sS -X POST "$BASE/gradio_api/call/v2/segment" \
  -H "Content-Type: application/json" \
  -d "{\"image\": {\"path\": \"$FILE_PATH\", \"meta\": {\"_type\": \"gradio.FileData\"}}, \"use_tta\": true, \"use_both_folds\": false}")
EVENT_ID=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['event_id'])" "$CALL_JSON")

# 3. Stream SSE result
curl -N "$BASE/gradio_api/call/segment/$EVENT_ID"
```

---

## 4. Running Locally

Checkpoint download, verification and local launch are documented in
[`../local_deployment.md`](../local_deployment.md); error messages and fixes are in
[`../deployment_errors.md`](../deployment_errors.md).

### Calibration File Precedence (`load_models()` in `deployment/app.py`)
1. `params_2model.json` (preferred if both fold checkpoints are present)
2. `params.json` (default active calibration file)
3. `params_1model.json` (fallback single-fold calibration; also enables single-fold toggling when 2 folds are loaded)
