"""Configuration, taken from the ``CFG`` class and ``RUN_PLAN`` of the final notebook."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    input_root: str = os.environ.get("SG_INPUT_ROOT", "/kaggle/input")
    work_dir: str = os.environ.get("SG_WORK_DIR", "outputs")
    seed: int = 42
    n_folds: int = 5
    crop_w: int = 800
    batch_size: int = 16
    num_workers: int = 4
    patience: int = 8
    lr: float = 3e-4
    decoder_lr_mult: float = 3.0
    weight_decay: float = 1e-4
    lovasz_w: float = 0.5
    presence_w: float = 0.3
    ema_decay: float = 0.998
    grad_clip: float = 5.0
    tta: bool = True
    session_hours: float = 11.5
    use_wandb: bool = True
    wandb_entity: str = "23f2004827-dl-genai-project"
    wandb_project: str = "23f2004827-t32026"


MAIN = dict(arch="Unet", encoder="resnet34", pretrained=True, up=2, epochs=22, minutes=250)

# Run plan of the final notebook: fold-0 U-Net, two comparison models, fold-1 U-Net.
RUN_PLAN = [
    dict(name="unet_r34_fold0", fold=0, **MAIN),
    dict(name="scratch_unet", fold=0, arch="ScratchUNet", encoder="custom", pretrained=False, up=1, epochs=10, minutes=50),
    dict(name="fpn_r18", fold=0, arch="FPN", encoder="resnet18", pretrained=True, up=1, epochs=10, minutes=50),
    dict(name="unet_r34_fold1", fold=1, **MAIN),
]
MAIN_RUNS = ["unet_r34_fold0", "unet_r34_fold1"]
COMPARE_RUNS = ["unet_r34_fold0", "scratch_unet", "fpn_r18"]

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
