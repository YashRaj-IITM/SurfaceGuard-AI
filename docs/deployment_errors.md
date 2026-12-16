# Deployment: error handling and troubleshooting

How [`deployment/app.py`](../deployment/app.py) behaves when something is wrong, and how to fix it.
Every behaviour listed under "App behaviour" is covered by
[`tests/test_deployment_app.py`](../tests/test_deployment_app.py), which runs in CI with `gradio` and
`spaces` stubbed out.

## How the app loads models

At start-up `load_models()` tries three calibration files in order and uses the first that works:

1. `params_2model.json`: the 2-fold ensemble
2. `params.json`
3. `params_1model.json`: the fold-0 model on its own

A file "works" when it parses, lists at least one model, every listed `<name>.pt` exists next to
`app.py`, and every checkpoint loads with `torch.load(weights_only=True)` and `load_state_dict`. If one
file fails, the app records the reason and tries the next. If all three fail, the app still starts, but
in an error state (`LOAD_ERROR`).

## App behaviour

| Situation | What the user sees | Fix |
|---|---|---|
| No checkpoint / params files next to `app.py` | Banner "⚠️ **Model files missing:** …" with the reason for each of the three files; clicking *Detect defects* raises *"Model files could not be loaded: …"* | Download them (see [`local_deployment.md`](local_deployment.md)) or upload them to the Space |
| `params*.json` lists a checkpoint that is not there | Same banner, naming the missing file (e.g. `FileNotFoundError('unet_r34_fold1.pt')`) | Upload that `.pt`, or use a params file that lists only the checkpoints you have |
| Checkpoint built for another architecture / class count, or corrupt | Same banner with the `load_state_dict` / `torch.load` error | Run `python -m surfaceguard.validation checkpoint <file>.pt <params>.json`, which explains what is wrong |
| *Detect defects* clicked with no image | Error toast *"Upload an image first."* | Upload an image |
| Image is not 128 × 800 | Prediction still runs; the summary says *"Input W×H was resized to 800×128, the training size."* | None needed; results are most reliable on native 128 × 800 images |
| Colour (RGB/RGBA) image | Converted to grayscale before inference | None needed |
| Only one fold checkpoint available | *"Use both fold models"* checkbox is disabled; the single calibrated model is used | Upload `unet_r34_fold1.pt` and `params_2model.json` to enable the ensemble |
| No GPU attached (CPU Basic hardware, local run) | `to_device()` falls back to CPU; the summary reports *"on CPU"* | None needed; expect ~1 s per image without TTA and ~5 s with TTA on a laptop CPU (see `experiments/2026-12-10_inference_benchmark_cpu`) |

## Platform-level errors (Hugging Face / ZeroGPU)

These come from the platform, not from `app.py`, so they are not covered by tests.

| Symptom | Likely cause | Fix |
|---|---|---|
| Space shows *Building* for a long time or *Build error* | `requirements.txt` conflict, or a `sdk_version` in `deployment/README.md` that the platform no longer offers | Read the build logs on the Space page; keep `gradio` out of `requirements.txt` (the SDK provides it) |
| *"You have exceeded your GPU quota"* | ZeroGPU daily quota for anonymous / free users | Sign in, wait for the quota to reset, or switch the Space to CPU hardware |
| *"GPU task aborted"* / time-out | A call ran longer than `@spaces.GPU(duration=60)` | Turn off TTA or the ensemble, or raise `duration` |
| Space *Sleeping* | No visits for a while | Open the page; it restarts in about a minute |
| Push to the Space rejected | Missing or read-only token | `hf auth login` with a **write** token; never commit the token |

## Output format notes

* In the app, an absent mask is shown as an empty string `""` in the RLE panel. In `submission.csv` the
  pipeline writes a single space `" "`, as the competition's sample submission expects.
  `python -m surfaceguard.validation submission` accepts both.
* RLE is column-major and 1-based, the same as `surfaceguard.rle.rle_encode`. The test suite checks that
  the app's copy of the encoder gives identical strings.
