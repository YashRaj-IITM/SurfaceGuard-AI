# Live Hugging Face Deployment Verification Report

> **Errata (added 2026-12-16; the report body below is unchanged historical evidence).**
> 1. **Timestamp.** The verification timestamp `2026-11-30T17:19Z–17:31Z` cannot be correct. According to the Hugging
>    Face API, the Space was created on 2026-12-10 at 14:36:57 UTC (commit `67635d7`), and the report itself cites
>    `lastModified: 2026-12-10T15:17:22Z`. The observations match the Space as it was between commits `e1b8329`
>    (2026-12-10 15:17 UTC) and `2344ea2` (2026-12-10 20:26 UTC). The exact time of verification is not recorded elsewhere.
> 2. **Single-fold status.** This report is superseded by Space commit `2344ea2` (2026-12-10 20:26 UTC, "Deploy final
>    two-fold ResNet34 ensemble with calibrated thresholds"). Since then the Space has held `unet_r34_fold1.pt` and
>    `params_2model.json`, and its `params.json` lists both folds (4,558 OOF images, all presence gates 0). The statement
>    in finding 4 that the Space served a single fold "as of 2026-12-11" contradicts that commit.
> 3. **Thresholds.** The `params.json` values quoted in section 2 (including `defect_b cls_thr=0.2`) are the earlier
>    single-fold calibration (2,279 OOF images). They are not the current deployed values (0.20 / 0.10 / 0.30 / 0.30,
>    minimum areas 50 / 100 / 100 / 100, presence gates 0).
> 4. **Scope.** The latencies below were measured on the live ZeroGPU Space and include upload and queueing. They are not
>    comparable with the local CPU benchmark in `experiments/2026-12-10_inference_benchmark_cpu/`.

**Target Space:** https://huggingface.co/spaces/YashRaj1812/SurfaceGuard-AI  
**Direct Space Runtime Host:** https://yashraj1812-surfaceguard-ai.hf.space  
**Verification Timestamp:** `2026-11-30T17:19Z` – `2026-11-30T17:31Z` (`22:49` – `23:01 IST`)  
**Verification Method:** Live HTTP/HTTPS API inspection (`/api/spaces/...`, `/gradio_api/openapi.json`, `/gradio_api/info`, raw repo files) and end-to-end multipart upload + Gradio SSE inference calls against real competition test images.

---

## 1. Space Metadata & Runtime Health

Retrieved from `https://huggingface.co/api/spaces/YashRaj1812/SurfaceGuard-AI`:

| Field | Observed Value |
|---|---|
| Space ID | `YashRaj1812/SurfaceGuard-AI` (`_id: 6b1ab909dd827b75b774a011`) |
| Visibility / Status | `public`, `gated: false`, `disabled: false` |
| SDK / Versions | `gradio` `6.33.0`, Python `3.12.12`, `spaces` (`pySpacesVersion: 0.52.1`) |
| Hardware Runtime | `zero-a10g` (ZeroGPU), stage `RUNNING`, domain stage `READY` (`1/1` replica) |
| Deployed Commit SHA | `e1b8329f7181ccc716ae566d373877b73b942c3d` (`lastModified: 2026-12-10T15:17:22.000Z`) |
| HTTP Front-End Check | `HTTP/2 200` (`content-type: text/html; charset=utf-8`) |
| Storage Used | `98,631,974` bytes (~94.1 MB) |

### Deployed File Inventory (`siblings`)

| File on Space | Status | Purpose |
|---|---|---|
| `app.py` | Present | Gradio + ZeroGPU application |
| `README.md` | Present | Space card metadata (`sdk_version: 6.33.0`, `python_version: 3.12.12`) |
| `requirements.txt` | Present | Runtime dependencies (`torch>=2.8`, `segmentation-models-pytorch==0.6.0`, `opencv-python-headless`, `numpy`, `pandas`, `spaces`) |
| `unet_r34_fold0.pt` | Present | Fold-0 U-Net ResNet34 scSE EMA checkpoint (24,565,629 params) |
| `params.json` | Present | Single-model (`unet_r34_fold0`) calibrated thresholds (`oof_images: 2279`) |
| `params_1model.json` | Present | Identical single-model calibration JSON |
| `oof_unet_r34_fold0.npz` | Present | Fold-0 OOF stats (uploaded to Space, not used at runtime by `app.py`) |
| `unet_r34_fold1.pt` | **Absent** | Space currently operates in **single-fold mode** (`use_both_folds` checkbox is disabled when `len(MODELS) == 1`) |
| `params_2model.json` | **Absent** | Not needed until `unet_r34_fold1.pt` is uploaded |
| `examples/` | **Absent** | Optional example strip images not uploaded |

### Diff Between Live Space and Primary Repository (`deployment/`)

* `deployment/README.md` and `deployment/requirements.txt` match the live Space identically.
* Live `app.py` differs from `deployment/app.py` by 2 lines at the `gr.Dataframe` declaration:
  * **Live Space `app.py`:** explicitly passes `headers=["defect", "detected", "area (px)", "area (%)", "presence prob.", "max pixel prob."]`.
  * **Repo `deployment/app.py`:** omits `headers=...` and infers headers from the returned `pd.DataFrame`.
  * **Resolved after this report:** `deployment/app.py` was synced to the live file (Space commit `e1b8329`); `diff` against the live `app.py`, `requirements.txt` and `README.md` is now empty.

---

## 2. Live API Schema Verification

`GET https://yashraj1812-surfaceguard-ai.hf.space/gradio_api/openapi.json` and `/gradio_api/info` returned valid schemas exposing:
* `POST /gradio_api/upload` (multipart file upload)
* `POST /gradio_api/call/v2/segment` (parameters: `image`, `use_tta`, `use_both_folds`)
* `GET /gradio_api/call/segment/{event_id}` (SSE stream returning `[overlay_image, summary_markdown, per_class_dataframe, rle_json]`)

Active `params.json` thresholds observed on the live Space:
* `defect_a`: `thr=0.2`, `min_area=50`, `cls_thr=0.0`
* `defect_b`: `thr=0.125`, `min_area=200`, `cls_thr=0.2`
* `defect_c`: `thr=0.35`, `min_area=25`, `cls_thr=0.0`
* `defect_d`: `thr=0.3`, `min_area=100`, `cls_thr=0.0`

---

## 3. Live End-to-End Inference Tests

Five API requests were executed directly against `https://yashraj1812-surfaceguard-ai.hf.space` (unauthenticated, without `HF_TOKEN`), using real test images from `industrial_dataset/public/test/` and one synthetic RGB edge-case PNG (`256x1600`):

| Test Case | Input Specs | `use_tta` | `use_both_folds` | Round-Trip Time | Observed Result |
|---|---|---|---|---|---|
| 1. `0ATN06ZB48.jpg` | 128x800 grayscale | `True` | `False` | **5.57 s** | `event: complete` — `**Result:** defect_c. Inference: 1 model(s) × 4 view(s) = 4 ...` + rendered `.webp` overlay URL |
| 2. `YZXKEWSUDD.jpg` | 128x800 grayscale | `True` | `False` | **3.42 s** | `event: complete` — `**Result:** no defect.` + rendered `.webp` overlay URL |
| 3. `WAFNKCRR7Q.jpg` | 128x800 grayscale | `True` | `False` | **3.66 s** | `event: complete` — `**Result:** no defect.` + rendered `.webp` overlay URL |
| 4. `0ATN06ZB48.jpg` | 128x800 grayscale | `False` | `False` | 2.91 s | `event: error` — `ZeroGPU quota exceeded` (`You have exceeded your ZeroGPU runs limit. Authenticate with a Hugging Face token for more quota`) |
| 5. `sg_edge_rgb.png` | 256x1600 RGB PNG | `True` | `False` | 2.68 s | `event: error` — `ZeroGPU quota exceeded` (same anonymous IP quota block) |
| 6. `0ATN06ZB48.jpg` (retry ~3 min later) | 128x800 grayscale | `True` | `False` | 5.05 s | `event: error` — `{"error": "AssertionError", "duration": 10, "visible": true, "title": "ZeroGPU worker error"}` |

---

## 4. Findings & Actionable Recommendations

1. **Deployment is live and functional for interactive inference:** Initial requests execute end-to-end on ZeroGPU (`zero-a10g`) in **3.42–5.57 s** (including file upload, 4-view TTA inference, and overlay generation).
2. **Anonymous ZeroGPU quota limits rapid automated testing:** After 3 unauthenticated runs from the same IP, Hugging Face throttles subsequent calls with `ZeroGPU quota exceeded`. Automated API callers should send `X-HF-Authorization: Bearer $HF_TOKEN` (as documented in the Space's `/agents.md`).
3. **Intermittent ZeroGPU worker `AssertionError` observed on retry:** In `deployment/app.py`, `DEVICE = "cuda" if os.environ.get("SPACE_ID") or torch.cuda.is_available() else "cpu"` moves models to CUDA during module import (`load_models()`) rather than lazily inside `@spaces.GPU` or keeping weights on CPU until worker dispatch. Aligning model device initialization with ZeroGPU's `spaces` lifecycle (moving tensors inside the GPU-decorated function or ensuring clean CPU-to-GPU placement) should be evaluated to prevent worker-state `AssertionError`.
4. **Single-fold active (`unet_r34_fold0.pt` only — two-fold upgrade pending compatible artifacts):** As of `2026-12-11`, the live Space still serves only the earlier single-fold `unet_r34_fold0.pt` + `params.json` (`oof_images=2279`, `oof_tuned.score=0.7433`, `thr=0.2/0.125/0.35/0.3`). Local `~/Downloads/` lacks `unet_r34_fold1.pt` and `params_2model.json`, and local `params.json` (`0.7433`) does not match the final executed Kaggle notebook's [`submissions_oof.json`](../../experiments/2026-12-10_final_two_fold_run/submissions_oof.json) (`0.7444` 1-model / `0.7431` 2-model). Do not overwrite the functional Space until `unet_r34_fold0.pt`, `unet_r34_fold1.pt`, and matching `params*.json` are downloaded together from the final Kaggle output.
5. **Sync `deployment/app.py` and `gr.Dataframe` headers:** Reconcile the minor 2-line `headers=[...]` difference between the live Space `app.py` and the repository's `deployment/app.py`, and remove unused `oof_unet_r34_fold0.npz` from the Space to reduce storage footprint.
