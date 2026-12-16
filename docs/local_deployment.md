# Local deployment and checkpoint retrieval

The Gradio app in [`deployment/app.py`](../deployment/app.py) is the same file that runs on the
Hugging Face Space <https://huggingface.co/spaces/YashRaj1812/SurfaceGuard-AI>. Trained weights are
not stored in this repository (see [`models/README.md`](../models/README.md)), so they have to be
fetched before the app can run locally.

## 1. What the live Space serves

> **Update (2026-12-16, Hugging Face API).** The table below describes the Space between 15:17 and 20:26 UTC on
> 2026-12-10. Since commit `2344ea2` (2026-12-10 20:26 UTC) the Space also holds `unet_r34_fold1.pt` and
> `params_2model.json`, and its `params.json` lists both folds (4,558 OOF images, objective `pooled`). The deployed
> app therefore runs the **2-fold ensemble** by default. The single-fold description below is historical.

As of 2026-12-10 the Space contains (checked with the Hugging Face API):

| File | Size | Contents |
|---|---|---|
| `unet_r34_fold0.pt` | 98.4 MB | U-Net ResNet34 (scSE, 2x input), fold 0, EMA weights |
| `params.json`, `params_1model.json` | 1.3 KB each | per-class `thr`, `min_area`, `cls_thr`; both list `models: ["unet_r34_fold0"]`, tuned on 2,279 out-of-fold images (`objective: pooled`) |
| `oof_unet_r34_fold0.npz` | | out-of-fold predictions used for that tuning (not needed by the app) |

So the deployed app runs **one fold-0 model**, not the 2-fold ensemble described in the final
notebook. The app's "Use both fold models" checkbox is disabled unless a second checkpoint and
`params_2model.json` are uploaded.

`python -m surfaceguard.validation checkpoint` reports `[OK]` for all three files: the checkpoint
rebuilds, loads strictly and runs a forward pass at 128 x 800 (24.55 M parameters).

## 2. Retrieve the checkpoints

**Option A: from the Space** (public, no token needed)

```bash
pip install huggingface_hub
hf download YashRaj1812/SurfaceGuard-AI --repo-type space \
    --include "unet_r34_fold*.pt" --include "params*.json" --local-dir deployment
```

or, without the CLI:

```bash
for f in unet_r34_fold0.pt params.json params_1model.json; do
  curl -fL -o "deployment/$f" "https://huggingface.co/spaces/YashRaj1812/SurfaceGuard-AI/resolve/main/$f"
done
```

`git clone` of the Space also works, but needs `git lfs` for the `.pt` file.

**Option B: from your own training run.** `python -m surfaceguard.train` (or the final notebook on
Kaggle) writes `unet_r34_fold0.pt`, `unet_r34_fold1.pt`, `params.json` and `params_{1,2}model.json`
to the work directory (`/kaggle/working` on Kaggle). Download them from the notebook's **Output**
tab, or with the Kaggle CLI: `kaggle kernels output <your-user>/<notebook-slug> -p outputs`.
Copy the `.pt` files and the matching `params*.json` next to `deployment/app.py`.

**Verify before running:**

```bash
PYTHONPATH=src python -m surfaceguard.validation checkpoint \
    deployment/unet_r34_fold0.pt deployment/params.json
```

This exits with status 1 if a checkpoint is missing, corrupt, has the wrong number of classes or
cannot be served by the app (the app only serves single-channel smp `Unet` / `FPN` models, not
`ScratchUNet`), or if `params.json` lists a checkpoint that is not in the folder.

## 3. Run the app locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r deployment/requirements.txt "gradio==6.33.0"   # the Space pins sdk_version 6.33.0
cd deployment && python app.py                              # http://127.0.0.1:7860
```

* `spaces` (ZeroGPU) is listed in `deployment/requirements.txt`. Outside a Space its `@spaces.GPU`
  decorator does nothing, so the same file runs locally.
* The app uses CUDA when it is available (or when `SPACE_ID` is set) and otherwise falls back to CPU.
* Put a few 128 x 800 `.jpg` files in `deployment/examples/` to get clickable examples. The folder is
  git-ignored because the competition images may not be redistributed.

## 4. Deploy an update to the Space

Upload `app.py`, `requirements.txt`, `README.md` (it holds the Space configuration header) and the
checkpoint / params files:

```bash
hf upload YashRaj1812/SurfaceGuard-AI deployment . --repo-type space   # needs a write token: hf auth login
```

Never commit the token. See [`deployment_errors.md`](deployment_errors.md) for the errors the
app can show and how to fix them.
