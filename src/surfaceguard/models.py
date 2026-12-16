"""Model architectures, loss and EMA (notebook section 7).

* U-Net with an ImageNet ResNet34 encoder and scSE decoder attention (main model, 2x input upscaling).
* ScratchUNet: four-level encoder-decoder with skip connections, random initialisation.
* FPN with an ImageNet ResNet18 encoder.
All three output 4 mask logits and 4 presence logits (auxiliary classification head).
"""
from __future__ import annotations

import copy

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ScratchUNet(nn.Module):
    def __init__(self, in_ch: int, n_classes: int):
        super().__init__()
        self.encoder = nn.ModuleList([conv_block(in_ch, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128)])
        self.decoder = nn.ModuleList([conv_block(128 + 64, 64), conv_block(64 + 32, 32), conv_block(32 + 16, 16)])
        self.head = nn.Conv2d(16, n_classes, 1)
        self.presence = nn.Linear(128, n_classes)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.encoder):
            x = block(x)
            skips.append(x)
            if i < 3:
                x = F.max_pool2d(x, 2)
        cls = self.presence(x.amax((2, 3)))
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        return self.head(x), cls


def build_model(arch: str, encoder: str, pretrained: bool, in_ch: int = 1, n_classes: int = 4, up: int = 1) -> nn.Module:
    if arch == "ScratchUNet":
        model = ScratchUNet(in_ch, n_classes)
    else:
        kw = dict(in_channels=in_ch, classes=n_classes, aux_params=dict(pooling="max", dropout=0.2, classes=n_classes))
        if arch == "Unet":
            kw["decoder_attention_type"] = "scse"
        model = getattr(smp, arch)(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, **kw)
    model.up = up
    return model


def net_forward(model: nn.Module, x: torch.Tensor):
    """Optional input upscaling, reflect-pad to a multiple of 32, then crop / downscale the logits back."""
    h, w = x.shape[-2:]
    up = model.up
    if up != 1:
        x = F.interpolate(x, scale_factor=up, mode="bilinear", align_corners=False)
    H, W = x.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    seg, cls = model(x)
    seg = seg[..., :H, :W]
    if up != 1:
        seg = F.interpolate(seg, size=(h, w), mode="area")
    return seg, cls


class SegLoss(nn.Module):
    """BCE + Dice + lovasz_w * Lovasz on masks, plus presence_w * BCE on the presence head."""

    def __init__(self, lovasz_w: float = 0.5, presence_w: float = 0.3):
        super().__init__()
        self.dice = smp.losses.DiceLoss("multilabel", from_logits=True)
        self.lovasz = smp.losses.LovaszLoss("multilabel", from_logits=True, per_image=False)
        self.bce = nn.BCEWithLogitsLoss()
        self.lovasz_w, self.presence_w = lovasz_w, presence_w

    def forward(self, seg, cls, m, c):
        return (self.bce(seg, m) + self.dice(seg, m) + self.lovasz_w * self.lovasz(seg, m)
                + self.presence_w * self.bce(cls, c))


class EMA:
    """Exponential moving average of weights with the notebook's warm-up schedule."""

    def __init__(self, model: nn.Module, decay: float):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def save_checkpoint(path, module: nn.Module, arch, encoder, up, is_gray, pretrained, fold):
    torch.save(dict(arch=arch, encoder=encoder, up=up, gray=is_gray, pretrained=pretrained, fold=fold,
                    state={k: v.detach().cpu() for k, v in module.state_dict().items()}), path)


def load_checkpoint(path, device="cpu", n_classes: int = 4) -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ck["arch"], ck["encoder"], pretrained=False, in_ch=1 if ck["gray"] else 3,
                        n_classes=n_classes, up=ck["up"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()
