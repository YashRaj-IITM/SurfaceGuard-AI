# Security and Dependency Audit

**Audit Scope:**
1. Primary repository: `/Users/yashraj/Documents/dl-genai-project-26-t1` (`src/`, `deployment/`, `scripts/`, `tests/`, `notebooks/`, `experiments/`, `.gitignore`, `requirements.txt`).
2. Local workspace artifacts in `~/Downloads` (`SurfaceGuard*.ipynb`, `*23f2004827*.ipynb`, `SurfaceGuard-HF-Space*`, `unet_r34_fold0.pt`).
3. Live Hugging Face Space: `YashRaj1812/SurfaceGuard-AI`.

---

## 1. Credential & Secret Scan Results

| Target | Finding | Severity | Status / Action |
|---|---|---|---|
| Primary repo `src/`, `deployment/`, `scripts/`, `tests/` | **0 hardcoded credentials** (`WANDB_API_KEY` read strictly via `os.environ` or `kaggle_secrets.UserSecretsClient`) | Info | **Clean** |
| Primary repo `notebooks/kaggle_runs/` & `DL-23f2004827-notebook-t32026-final.ipynb` | **0 hardcoded keys** (`wandb` logs show key loaded from Kaggle Secrets) | Info | **Clean** |
| Primary repo `.gitignore` | Ignores `.env`, `.env.*`, `.netrc`, `kaggle.json`, `*.pem`, `*.pt`, `*.pth`, `wandb/`, `input/`, `outputs/` | Info | **Good** |
| `~/Downloads/dl-23f2004827-notebook-t22026*.ipynb` (18 older T2-2026 files) | **Hardcoded W&B API key detected** (18 `wandb.login(key="...")` occurrences across earlier-term notebooks; re-counted 2026-12-10, key not reproduced here) | **CRITICAL** | **Do NOT commit or copy T2-2026 notebooks from Downloads**; rotate that W&B key if still active |

---

## 2. Code Security & Deserialization Findings

### Finding SEC-01: Unsafe `torch.load` Without `weights_only=True` in Notebooks (CWE-502)

* **Verified locations:**
  * `notebooks/DL-23f2004827-notebook-t32026-final.ipynb`: `torch.load(ckpt, map_location=dev)` and `torch.load(path, map_location=dev)`
  * `notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb`: `torch.load(path, map_location='cpu')` (4 occurrences)
  * `notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb`: `torch.load(..., weights_only=False)`
  * Legacy `~/Downloads/SurfaceGuard-HF-Space/app.py`: `torch.load(..., map_location="cpu")` (already fixed in repo `deployment/app.py`)
* **Current status in `src/` & `deployment/`:** `src/surfaceguard/models.py` (line 116), `src/surfaceguard/train.py` (line 165), and `deployment/app.py` (line 62) **already use `weights_only=True`**.
* **Risk & recommendation:** Loading untrusted `.pt` checkpoints without `weights_only=True` enables arbitrary pickle code execution, and PyTorch `>=2.6` defaults `weights_only=True` anyway (causing notebook crashes if non-tensor objects were stored). Update `DL-23f2004827-notebook-t32026-final.ipynb` to pass `weights_only=True` on any future notebook edit.

### Finding SEC-02: ZeroGPU Public Endpoint Rate/Quota Exposure

* **Verified behavior:** Live testing of `https://yashraj1812-surfaceguard-ai.hf.space/gradio_api/call/v2/segment` confirmed that anonymous requests are public (`gated: false`) and share ZeroGPU quota until `ZeroGPU quota exceeded` triggers after 3 rapid calls.
* **Mitigation:** Expected behavior for a public demo Space; `max_size=16` queue cap in `deployment/app.py` prevents unbounded memory queuing. Avoid exposing `oof_*.npz` on the Space if not needed (`oof_unet_r34_fold0.npz` is currently uploaded to the Space).

### Finding SEC-03: No Path Traversal in `deployment/app.py`

* `app.py` loads only fixed JSON filenames (`params_2model.json`, `params.json`, `params_1model.json`) and validates `info["models"]` against `ROOT / f"{name}.pt"`. Image uploads are handled by Gradio as numpy arrays (`type="numpy"`), avoiding user-controlled file path reads.

---

## 3. Dependency Hygiene Audit

### `requirements.txt` (Training / Local Package)
```text
torch>=2.8
segmentation-models-pytorch==0.6.0
opencv-python-headless>=4.8
numpy>=1.26
pandas>=2.0
scikit-learn>=1.3
matplotlib>=3.7
tqdm>=4.66
wandb>=0.17
pytest>=8.0
```
* **Good:** `segmentation-models-pytorch==0.6.0` is strictly pinned (important because `smp` decoder/loss APIs change across minor versions).
* **Risk (`>=` lower bounds only):** Unbounded upper versions for `torch>=2.8`, `numpy>=1.26`, `wandb>=0.17`, and `opencv-python-headless>=4.8` can introduce breaking changes over time (e.g., PyTorch 2.x `autocast`/`GradScaler` API shifts or NumPy 2.x ABI incompatibilities with older compiled wheels).

### `deployment/requirements.txt` (Hugging Face Space)
```text
torch>=2.8
segmentation-models-pytorch==0.6.0
opencv-python-headless
numpy
pandas
spaces
```
* **Risk (Unpinned runtime packages):** `opencv-python-headless`, `numpy`, `pandas`, and `spaces` have no version constraints at all, and `gradio` (`6.33.0`) is pinned only in `deployment/README.md` frontmatter (`sdk_version: 6.33.0`). A Hugging Face Space rebuild could pull an incompatible `spaces` or `numpy` release.
* **Recommendation:** Pin tested upper bounds or exact minor ranges in `deployment/requirements.txt` (e.g., `spaces>=0.40,<1.0`, `numpy>=1.26,<3.0`, `pandas>=2.0,<3.0`, `opencv-python-headless>=4.8,<5.0`) and add `pip-audit` / `safety` checks to pre-release QA.
