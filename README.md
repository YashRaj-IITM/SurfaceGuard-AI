# SurfaceGuard AI - 23f2004827

DL & GenAI Project (T3-2026): industrial surface anomaly segmentation.

**Student:** Yash Raj · **Roll number:** 23f2004827 · IIT Madras BS, BSDA2001P Introduction to DL and GenAI Project

Pixel-level segmentation of four industrial surface defect types (`defect_a` to `defect_d`) in
128 × 800 grayscale images. Predictions are written as run-length-encoded masks for the Kaggle competition.

| | |
|---|---|
| Live demo | https://huggingface.co/spaces/YashRaj1812/SurfaceGuard-AI |
| W&B project | https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026 |
| Technical report | [`reports/SurfaceGuard_AI_23f2004827_Report.pdf`](reports/SurfaceGuard_AI_23f2004827_Report.pdf) |
| Final notebook | [`notebooks/DL-23f2004827-notebook-t32026-final.ipynb`](notebooks/DL-23f2004827-notebook-t32026-final.ipynb) |

## Publication provenance

This public repository is a snapshot of the existing IIT Madras course project. Original notebook execution records and historical documentation are retained; the original Git branches and commit history are not recreated here. This is a research prototype, not a production-certified inspection system.

## Repository layout

```
notebooks/
  DL-23f2004827-notebook-t32026-final.ipynb   consolidated final pipeline, executed on Kaggle 2026-12-10 (with outputs)
  milestone-1.ipynb ... milestone-5.ipynb     per-milestone reconstructions (2026-12-10) of the final notebook
  kaggle_runs/                                executed Kaggle notebooks, unmodified, with outputs
src/train.py, src/inference.py                entry points at the paths the course guidelines suggest
src/surfaceguard/                             modular version of the notebook pipeline
  config.py      hyper-parameters and run plan
  rle.py         column-major, 1-based RLE encode / decode / validation
  data.py        data discovery, preprocessing, augmentation, datasets, stratified splits, sampling weights
  models.py      U-Net ResNet34 (scSE), ScratchUNet, FPN ResNet18, loss, EMA, checkpoints
  metrics.py     competition-style score, per-class threshold / area / presence search, metrics
  train.py       training loop, three-model comparison, submission (CLI)
  inference.py   TTA, fold ensembling, post-processing, submission writer (CLI)
  validation.py  dataset / annotation, checkpoint / params.json and submission.csv checks (CLI)
  benchmark.py   inference latency and memory benchmark (CLI)
scripts/extract_kaggle_run.py                 parses experiment records from executed notebook outputs
experiments/                                  experiment log and records extracted from the Kaggle runs
deployment/                                   Hugging Face Space (Gradio + ZeroGPU)
models/                                       checkpoint documentation (weights are not committed)
reports/                                      technical report
DEVELOPMENT_HISTORY.md                        forensic project timeline (original dev dates vs. Git commits)
docs/                                         architecture, deployment, analysis, security, guides, milestones
tests/                                        unit, regression, validation and deployment smoke tests
.github/workflows/tests.yml                   CI: syntax checks and tests on CPU
```

## Documentation

| Topic | Document |
|---|---|
| Model architectures | [U-Net ResNet34 + scSE](docs/architecture/unet_resnet34_scse.md) · [ScratchUNet](docs/architecture/scratch_unet.md) · [FPN ResNet18](docs/architecture/fpn_resnet18.md) |
| Data, training and inference flow | [docs/architecture/data_and_inference_flow.md](docs/architecture/data_and_inference_flow.md) |
| Deployment | [User guide](docs/deployment/user_guide.md) · [Local setup and checkpoints](docs/local_deployment.md) · [Errors and troubleshooting](docs/deployment_errors.md) · [Live verification report](docs/deployment/live_verification_report.md) |
| Results analysis | [Model limitations and failure cases](docs/analysis/model_limitations_and_failure_cases.md) |
| Environment and Kaggle issues | [docs/guides/environment_and_kaggle_troubleshooting.md](docs/guides/environment_and_kaggle_troubleshooting.md) |
| Reproducibility | [Checklist](docs/reproducibility/reproducibility_checklist.md) · [Experiment log](experiments/README.md) · [Development history](DEVELOPMENT_HISTORY.md) |
| Security | [Credential, deserialization and dependency audit](docs/security/security_and_dependency_audit.md) |
| Development timeline | [Dates and independent evidence](#development-timeline) |
| Milestones (course Section 8) | [Requirement mapping](docs/milestones/README.md) · notebooks: [1](notebooks/milestone-1.ipynb) · [2](notebooks/milestone-2.ipynb) · [3](notebooks/milestone-3.ipynb) · [4](notebooks/milestone-4.ipynb) · [5](notebooks/milestone-5.ipynb) (reconstructed 2026-12-10) |

## Course repository guidelines

How this repository maps to the [official sample repository](https://github.com/Photon-08/dl-genai-project-sample-repo):

| Guideline | Where it is here |
|---|---|
| Latest working notebook on `main` | [`notebooks/DL-23f2004827-notebook-t32026-final.ipynb`](notebooks/DL-23f2004827-notebook-t32026-final.ipynb) (consolidated, executed on Kaggle 2026-12-10 with outputs); earlier runs in [`notebooks/kaggle_runs/`](notebooks/kaggle_runs/) |
| Final training script | [`src/train.py`](src/train.py) → [`src/surfaceguard/train.py`](src/surfaceguard/train.py) |
| Final inference script | [`src/inference.py`](src/inference.py) → [`src/surfaceguard/inference.py`](src/surfaceguard/inference.py) |
| Utilities (`utils.py` in the template) | split by purpose: `rle.py`, `data.py`, `models.py`, `metrics.py`, `validation.py`, `benchmark.py` in [`src/surfaceguard/`](src/surfaceguard/) |
| Updated report | [`reports/SurfaceGuard_AI_23f2004827_Report.pdf`](reports/SurfaceGuard_AI_23f2004827_Report.pdf) (exact 6-page final report); verification & provenance notes in [`reports/README.md`](reports/README.md) |
| Deployment scripts | [`deployment/`](deployment/) (identical to the live Space) |
| `models/`, `requirements.txt`, `.gitignore` | present; weights are git-ignored and documented in [`models/README.md`](models/README.md) |
| Milestone notebooks for all five course milestones | `notebooks/milestone-{1..5}.ipynb`, **created retrospectively on 2026-12-10** (see below and the [mapping](docs/milestones/README.md)). The `milestone-1` to `milestone-5` branches belong to the original course repository and are **not part of this public snapshot**, which has a single commit on `main`. |

**About the milestone branches.** The project was developed in Kaggle notebooks and committed to this
repository afterwards, so milestone work was not done on separate branches at the time. To make the milestone
structure inspectable, `milestone-1` to `milestone-5` were created in the original course repository on
2026-12-10 (about 19:40 UTC; 2026-12-11 01:10 IST) from the original 2026-10-20 repository structure. They contain only authentic, unmodified artifacts with their own
evidence of date: the Kaggle runs of 2026-10-20, 2026-11-18 and 2026-11-30 and the records extracted from them.
*Correction (2026-12-16):* an earlier version of this paragraph said the branch commit dates were real and that no
history was backdated. Local Git records contradict this: the pre-rewrite references show the branches were created on
2026-12-11 01:09–01:10 IST, while later copies of the same branches carry author and committer dates of 2026-11-16 to
2026-11-18. Those later dates are not creation dates. Neither the branches nor that history are in this public
repository. The milestone notebooks
are reconstructions built from verbatim cells of the final notebook (not executed, no outputs). Separate milestone
reports do not exist for this project and were not created.

## Installation

```bash
git clone https://github.com/YashRaj-IITM/SurfaceGuard-AI.git
cd SurfaceGuard-AI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # or: export PYTHONPATH=src
python -m pytest -q         # all tests run on CPU with random weights; no data or GPU needed
```

The competition data is not included because it is restricted to Kaggle. Download it from the competition
page, or attach it to a Kaggle notebook. Then point `--input-root` (or `SG_INPUT_ROOT`) at the folder that
contains `train.csv`, `sample_submission.csv`, `train/` and `test/`.

## Usage

```bash
export WANDB_API_KEY=...    # optional; read from the environment, never hard-coded

# Full run plan of the final notebook: fold-0 U-Net, ScratchUNet, FPN, fold-1 U-Net,
# holdout comparison and a 2-fold ensemble submission.
python -m surfaceguard.train --input-root /path/to/competition --work-dir outputs

# Quick pipeline check: one model, one epoch, no W&B
python -m surfaceguard.train --input-root /path/to/competition --runs unet_r34_fold0 --epochs 1 --no-wandb

# Submission from saved checkpoints and outputs/params.json
python -m surfaceguard.inference --input-root /path/to/competition --work-dir outputs
```

Integrity checks (exit status 1 on any error) and benchmark:

```bash
python -m surfaceguard.validation dataset --input-root /path/to/competition            # files, RLE, image sizes
python -m surfaceguard.validation checkpoint outputs/unet_r34_fold0.pt outputs/params.json
python -m surfaceguard.validation submission outputs/submission.csv --sample /path/to/sample_submission.csv
python -m surfaceguard.benchmark --checkpoint outputs/unet_r34_fold0.pt --batch-sizes 1 8 --tta both
```

On Kaggle, the notebook in `notebooks/` runs end to end with a GPU T4, Internet on and the Kaggle
secret `WANDB_API_KEY`.

## Method

**Data.** 11,393 training and 3,000 test images (128 × 800, grayscale). 48.4 % of training images contain
no defect. Class frequency per image: `defect_a` 9.5 %, `defect_b` 2.7 %, `defect_c` 36.0 %, `defect_d` 15.0 %.
Images are normalised with mean 0.449 and SD 0.226. Training augmentation uses horizontal and vertical flips,
brightness/contrast jitter, Gaussian noise and blur. Images are sampled with weights proportional to
1/sqrt(class frequency) so rare defects appear more often.

**Splits.** Five folds, stratified on the per-image defect-presence pattern (seed 42). The fold-0 validation set
is split in half. The **calibration** half (1,139 images) is used for checkpoint selection and threshold tuning.
The **holdout** half (1,140 images) is used only to score the three-model comparison.

**Models** (all with 4 mask logits plus an auxiliary 4-way presence head):

| Model | Encoder | Init | Input | Params |
|---|---|---|---|---|
| U-Net + scSE decoder attention (main) | ResNet34 | ImageNet | 2× upscaled | 24.5 M |
| ScratchUNet (4-level encoder-decoder, skip connections) | custom | random | native | 0.49 M |
| FPN | ResNet18 | ImageNet | native | 13.0 M |

**Training.** The loss is BCE + Dice + 0.5 · Lovász on masks, plus 0.3 · BCE on presence. AdamW is used with
encoder LR 3e-4 and decoder LR 9e-4 (6e-4 for the scratch model), weight decay 1e-4 and a OneCycle schedule.
Training uses mixed precision, gradient clipping at 5 and EMA weights (decay 0.998). Early stopping has patience 8.

**Post-processing and inference.** Each class gets its own pixel threshold, minimum mask area and
presence-probability gate. These are chosen from a 1,800-combination grid per class, under both a per-class and a
pooled objective. Inference uses 4-view flip TTA; the final recipe also averages the two fold models.

**Score.** `S = 0.70 · foreground Dice + 0.20 · false-positive area score + 0.10 · empty-mask accuracy`.
The local implementation is a proxy, because the exact official false-positive formula was not published.

## Results

### Final run (executed final notebook, Kaggle run of 2026-12-10, 8 h 12 min on a Tesla T4)

Source: [`notebooks/DL-23f2004827-notebook-t32026-final.ipynb`](notebooks/DL-23f2004827-notebook-t32026-final.ipynb)
(all cells completed, no errors), parsed into [`experiments/2026-12-10_final_two_fold_run/`](experiments/2026-12-10_final_two_fold_run/). Independent holdout of 1,140 fold-0 images;
post-processing tuned only on the 1,139 calibration images.

| Metric (holdout) | U-Net ResNet34 | ScratchUNet | FPN ResNet18 |
|---|---|---|---|
| Epochs | 22 | 10 | 10 |
| Weighted proxy score | **0.7430** | 0.5472 | 0.6936 |
| Foreground Dice | **0.6404** | 0.3828 | 0.5715 |
| Macro pixel F1 | **0.6439** | 0.2536 | 0.5801 |
| Pixel accuracy | **0.9961** | 0.9817 | 0.9955 |
| Macro presence F1 | **0.7206** | 0.5085 | 0.6885 |
| Presence accuracy | **0.9375** | 0.8237 | 0.9228 |
| Training time | 222.9 min | 18.7 min | 14.7 min |
| W&B run | [4t8d3093](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/4t8d3093) | [qpbk232z](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/qpbk232z) | [t2nob2x5](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/t2nob2x5) |

Comparison table in W&B: [8mcodhtx](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/8mcodhtx).

**Submitted model:** 2-fold U-Net ResNet34 ensemble (fold 1: [fmnekz9v](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/fmnekz9v), 221.6 min) with 4-view TTA;
submission run [mjkshe20](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/mjkshe20). Post-processing per class (`defect_a`-`defect_d`): pixel thresholds
0.20 / 0.10 / 0.30 / 0.30, minimum total mask areas 50 / 100 / 100 / 100 px, presence gates 0. Pooled
out-of-fold metrics on 4,558 images: score 0.7431, foreground Dice 0.63965, false-positive score 0.99938, empty
accuracy 0.95434, macro pixel F1 0.63794, macro presence F1 0.74779, pixel accuracy 0.99598. These are tuned on
the same images, so they are optimistic; the holdout table is the independent estimate. Epoch history, training
curves, per-class results and error-analysis evidence: [`experiments/2026-12-10_final_two_fold_run/README.md`](experiments/2026-12-10_final_two_fold_run/README.md).

### Earlier three-model comparison (Kaggle run of 2026-11-30, shared holdout of 1,140 images)

Source: [`notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb`](notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb),
parsed into [`experiments/2026-11-30_three_model_comparison/`](experiments/2026-11-30_three_model_comparison/).
Tesla T4, total run time 4 h 01 min.

| Metric (holdout) | U-Net ResNet34 | ScratchUNet | FPN ResNet18 |
|---|---|---|---|
| Epochs completed | 8 | 5 | 3 |
| Weighted proxy score | **0.6504** | 0.4666 | 0.6406 |
| Foreground Dice | **0.5154** | 0.2858 | 0.5084 |
| False-positive area score | **0.9973** | 0.9516 | 0.9968 |
| Empty-mask accuracy | **0.9008** | 0.7624 | 0.8535 |
| Macro pixel F1 | **0.4854** | 0.1329 | 0.4312 |
| Pixel accuracy | **0.9927** | 0.9328 | 0.9911 |
| Macro presence F1 | **0.6396** | 0.4363 | 0.5577 |
| W&B run | [u695bdp4](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/u695bdp4) | [247y4wg1](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/247y4wg1) | [sill396o](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/sill396o) |

Per-class holdout pixel F1 (U-Net / Scratch / FPN): `defect_a` 0.408 / 0.090 / 0.348,
`defect_b` 0.311 / 0.075 / 0.155, `defect_c` 0.629 / 0.169 / 0.583, `defect_d` 0.593 / 0.198 / 0.639.

The pretrained U-Net is the strongest model overall. FPN comes within 0.01 of it with a smaller encoder and a
shorter run, and it beats the U-Net on `defect_d`. The three models differ in resolution, initialisation and
training budget, so the comparison cannot isolate the effect of pretraining.

### Kaggle leaderboard

The author supplied a Kaggle submission-history screenshot showing a score of **0.69551** for version 14, marked complete after the competition deadline. This is a separately recorded evaluation, not an official placement or a verified score for the December 10 notebook. The screenshot is not stored in this repository, and the notebook version behind version 14 is not identified, so the score is not attributed to the deployed two-fold ensemble. The original competition ran October 3–December 1, 2026.

Leaderboard scores are not printed by any notebook. The table below is taken from the technical report
(§6.2), which records them from the Kaggle submission history.

| Submission (as named in the report) | Kaggle score |
|---|---|
| Three-model run, version 13 (its 8 / 5 / 3-epoch models match the 2026-11-30 run above) | 0.57971 |

Other leaderboard entries in the report are not reproduced here because their source notebook is not part of
this repository. **The executed final notebook (2026-12-10) prints no leaderboard score**, so no leaderboard
score is attributed to its checkpoints; [`reports/README.md`](reports/README.md) flags that the canonical
report's `0.6838` (OOF `0.7313`) citation belongs to an earlier `2026-11-18` submission rather than the `2026-12-10` run (`0.7431` OOF).

### Earlier baseline (Kaggle run of 2026-11-18)

U-Net ResNet34, 20 epochs: cross-fitted surrogate 0.6079, but `defect_a` and `defect_b` were never detected.
See [`experiments/2026-11-18_unet_resnet34_baseline/summary.md`](experiments/2026-11-18_unet_resnet34_baseline/summary.md).

## Deployment

The Gradio app in [`deployment/`](deployment/) is deployed as a Hugging Face Space on ZeroGPU:
**https://huggingface.co/spaces/YashRaj1812/SurfaceGuard-AI**

You upload a grayscale surface strip. The app returns the predicted masks, a per-class table (detected or not,
area, image-level score) and the RLE strings in competition format. It loads the fold checkpoints and the tuned
`params*.json` from the Space; these are not stored in this repository (see [`models/README.md`](models/README.md)).

The interface in this repository (product work of 2026-12-16, after the original research) is an inspection
workstation built around the same `segment` function: the source strip and the prediction are shown on one
800 × 128 grid with a pixel ruler; the prediction can be viewed as an overlay, as masks only (with per-class hatch
patterns) or as the original, with adjustable opacity, contours and labels. These views are drawn from the masks
decoded from the returned RLE, so changing them never re-runs the model. The outcome panel reports the union area
of all detected classes, the measured inference time and the model/view configuration, and states plainly when no
region met the detection criteria. The three examples offered in the app are synthetic strips generated by
[`scripts/make_illustrative_examples.py`](scripts/make_illustrative_examples.py), because the competition images
may not be redistributed; the model's output on them is a genuine prediction but says nothing about accuracy. The
public API (`/segment`: image, TTA, both folds → overlay, summary, table, RLE) is unchanged. This interface has been live on
the Space since commit `6104244` (2026-12-16); the checkpoints, thresholds and `params*.json` were not changed.

Since Space commit `2344ea2` (2026-12-10 20:26 UTC) the live Space serves the **2-fold U-Net ensemble**
(`unet_r34_fold0.pt`, `unet_r34_fold1.pt`, `params_2model.json`; `params.json` lists both folds, tuned on 4,558
out-of-fold images with the thresholds of the final run) on ZeroGPU hardware (`zero-a10g`, per the Hugging Face API on
2026-12-16). Between 15:17 and 20:26 UTC that day it served the single fold-0 model. **No independent evaluation
score exists for the deployed ensemble:** its 0.7431 is the in-sample tuned out-of-fold score, and the 0.7430 holdout
score belongs to the single fold-0 model. Measured latencies in this repository are local CPU benchmarks of fold 0
only; ZeroGPU latency has not been benchmarked. To run the app locally, download the checkpoints and verify them as described in
[`docs/local_deployment.md`](docs/local_deployment.md).

## Development timeline

Development happened in Kaggle notebooks. Most of the code was committed to this repository only on
2026-12-10, so **Git commit dates are not the development dates**. The table separates the two. Execution
dates come from the notebooks' own metadata and from W&B, both of which are independent of Git.

| Date | What happened | Independent evidence (not Git) | Git commits |
|---|---|---|---|
| 2026-10-20 | Repository created; competition data accessed on Kaggle, dummy submission written | Kaggle papermill metadata in [`2026-10-20_dataset_listing.ipynb`](notebooks/kaggle_runs/2026-10-20_dataset_listing.ipynb) (run ~15:49 UTC) | `d901e7c`, `c29d752`, `1e6d4b0` (made on this date) |
| 2026-11-18 | U-Net ResNet34 baseline, 20 epochs, first full training run and submission | Cell execution timestamps 08:38 to 11:03 UTC in [`2026-11-18_unet_resnet34_baseline.ipynb`](notebooks/kaggle_runs/2026-11-18_unet_resnet34_baseline.ipynb); [summary](experiments/2026-11-18_unet_resnet34_baseline/summary.md). No W&B run was recorded for this notebook. | none on this date; added to Git on 2026-12-10 |
| 2026-11-30 | Three-model comparison (U-Net ResNet34, ScratchUNet, FPN ResNet18), 4 h 01 min on a Tesla T4 | Kaggle papermill metadata 13:19 to 17:20 UTC in [`2026-11-30_three_model_comparison.ipynb`](notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb); W&B runs [u695bdp4](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/u695bdp4), [247y4wg1](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/247y4wg1), [sill396o](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/sill396o) (timestamps kept by W&B); [records](experiments/2026-11-30_three_model_comparison/) | none on this date; added to Git on 2026-12-10 |
| 2026-12-10 | Final consolidated notebook executed on Kaggle (10:39-18:52 UTC: three-model comparison, 2-fold U-Net, submission), technical report, Hugging Face deployment; repository organised (modular `src/`, tests, CI, docs, milestone notebooks and branches) | Papermill metadata of the [executed final notebook](notebooks/DL-23f2004827-notebook-t32026-final.ipynb); W&B runs [4t8d3093](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/4t8d3093), [fmnekz9v](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/fmnekz9v), [qpbk232z](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/qpbk232z), [t2nob2x5](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/t2nob2x5), [8mcodhtx](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/8mcodhtx), [mjkshe20](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/mjkshe20); Hugging Face Space commit `e1b8329` (15:17 UTC) | all other commits (made on this date) |

**Evidence that development spanned more than three weeks (2026-10-20 to 2026-12-10)** that does not depend
on Git:

* **Notebook metadata:** the three executed notebooks above are byte-for-byte copies of the Kaggle downloads,
  with their original execution timestamps (`metadata.papermill`, per-cell `metadata.execution`).
  [`experiments/README.md`](experiments/README.md) lists them.
* **W&B:** the [project](https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026) holds the 2026-11-30 and 2026-12-10 runs with server-side timestamps.
* **Kaggle version history:** every saved version of the competition notebook is timestamped in the author's
  Kaggle account (*Code → notebook → Version history*); it can be shown in the viva. Public Kaggle links
  are not recorded in this repository.

A longer, evidence-by-evidence account (including a two-fold run on 2026-11-18 that exists only as a local
archive and in the technical report) is in [`DEVELOPMENT_HISTORY.md`](DEVELOPMENT_HISTORY.md).

**Git history disclosure:** this public repository is a single-commit snapshot (`1ed1ec7`, 2026-12-16). Commit
hashes cited elsewhere in the documentation (for example `d901e7c`, `26df18a`) refer to the original course repository
and are not in this snapshot. See the correction above about milestone-branch dates.
The `milestone-1` to `milestone-5` branches and notebooks were created on 2026-12-10 as retrospective
reconstructions (see [`docs/milestones/README.md`](docs/milestones/README.md)).

## Reproducibility notes

* The executed notebooks in `notebooks/kaggle_runs/` are byte-for-byte copies of the Kaggle downloads. Their
  cell metadata keeps the original execution timestamps.
* The final consolidated notebook is the executed Kaggle run of 2026-12-10 (byte-for-byte download, outputs and
  metadata intact). Its code is identical to the earlier unexecuted copy (commit `26df18a`).
* `src/surfaceguard` reproduces the final notebook's functions with explicit arguments in place of notebook globals.
  It has been syntax-checked, unit-tested and smoke-tested on a small synthetic dataset, but has not been re-run
  end to end on the full dataset.
* Two bugs found in the smoke test were fixed after the Kaggle runs and have regression tests: OneCycleLR failed
  for runs with very few steps, and comparison-only runs (`--runs scratch_unet`) crashed at the submission step.
  Neither affects the full-size Kaggle runs reported above (hundreds of steps per epoch, U-Net always trained).
* The W&B API key is read from the `WANDB_API_KEY` Kaggle secret or environment variable. No credentials,
  competition data or model weights are committed.
* Development, modularization, documentation, and verification were AI-assisted (Claude and Antigravity), as recorded in [`reports/README.md`](reports/README.md) (the PDF itself omits this disclosure); reported metrics come only from completed runs.
