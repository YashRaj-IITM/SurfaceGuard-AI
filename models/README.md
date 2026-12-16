# Model checkpoints

Checkpoints are **not** stored in this repository (`*.pt` / `*.pth` are git-ignored). They are
produced in the Kaggle working directory by the notebooks or by `python -m surfaceguard.train`.

| File | Produced by | Contents |
|---|---|---|
| `unet_r34_fold0.pt`, `unet_r34_fold1.pt` | final notebook / `surfaceguard.train` | EMA weights of the U-Net ResNet34 (scSE) per fold |
| `scratch_unet.pt`, `fpn_r18.pt` | final notebook / `surfaceguard.train` | comparison models |
| `Unet_resnet34_up2.pt`, `ScratchUNet_custom_up1.pt`, `FPN_resnet18_up1.pt` | Kaggle run of 2026-11-30 | the three models reported in `experiments/2026-11-30_three_model_comparison` |
| `params.json`, `params_1model.json`, `params_2model.json` | `make_submission` | per-class `thr`, `min_area`, `cls_thr` tuned on out-of-fold data |

Checkpoint format (`torch.save` dict): `arch`, `encoder`, `up`, `gray`, `pretrained`, `fold`, `state`
(state dict). Load with `surfaceguard.models.load_checkpoint(path)`.

To run the Hugging Face Space (`deployment/`), upload the fold checkpoints and the matching
`params*.json` to the Space next to `app.py`.

Retrieval and verification steps (from the Space or a Kaggle run) are in
[`docs/local_deployment.md`](../docs/local_deployment.md).

## Checkpoints of the final run (2026-12-10)

The executed final notebook produced `unet_r34_fold0.pt`, `unet_r34_fold1.pt`, `scratch_unet.pt`, `fpn_r18.pt`
and `params.json` / `params_1model.json` / `params_2model.json` in its Kaggle output (results in
[`experiments/2026-12-10_final_two_fold_run/`](../experiments/2026-12-10_final_two_fold_run/)). The 2-fold
parameters are thresholds 0.20 / 0.10 / 0.30 / 0.30, minimum areas 50 / 100 / 100 / 100, presence gates 0.

**Deployment status (corrected 2026-12-16):** an earlier version of this note said the Space still served only the
single-fold checkpoint. That was true only between Space commits `e1b8329` (15:17 UTC) and `2344ea2` (20:26 UTC) on
2026-12-10. Since `2344ea2` the Space holds `unet_r34_fold1.pt` and `params_2model.json`, and its `params.json`
lists both folds (4,558 OOF images, the final run's thresholds), per the Hugging Face API. On 2026-12-16 the
downloaded two-fold artifacts were run locally on CPU for functional checks only. The live two-fold Space has not
been re-verified, and no independent score exists for the ensemble.
