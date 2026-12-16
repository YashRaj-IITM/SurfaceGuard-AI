# Architecture: U-Net with ResNet34 Encoder and scSE Attention

**Model identifier:** `unet_r34_fold0` / `unet_r34_fold1` (`Unet_resnet34_up2` in the 2026-11-30 comparison)  
**Source implementation:** `src/surfaceguard/models.py` (`build_model`, `net_forward`)  
**Verified checkpoint:** `unet_r34_fold0.pt` (340 state-dict tensors, **24,546,575 trainable parameters**; 24,565,629 values when BatchNorm running statistics are included)

---

## Summary Specification

| Component | Configuration | Trainable Parameters (counted with `model.parameters()`) |
|---|---|---|
| Input wrapper (`net_forward`) | `up=2` bilinear upscale (`128x800` to `256x1600`), reflect-pad to multiple of 32 (`0` pad for `256x1600`) | — |
| Encoder (`smp.Unet` backbone) | ResNet34, ImageNet pretrained (`in_channels=1` conv1 `(64, 1, 7, 7)`) | 21,278,400 |
| Decoder (`decoder.blocks.0..4`) | 5 U-Net blocks with **scSE** (Concurrent Spatial & Channel Squeeze-and-Excitation) before and after conv pairs | 3,265,543 |
| Segmentation head | `Conv2d(16, 4, kernel_size=3, padding=1)` + area downscale (`256x1600` to `128x800`) | 580 |
| Auxiliary presence head | Global Max Pooling -> Dropout (`p=0.2`) -> `Linear(512, 4)` | 2,052 |
| **Total** | **Dual-head segmentation + multi-label presence** | **24,546,575** |

---

## Architecture Diagram

```mermaid
flowchart TB
    IN["Input Grayscale Tensor<br/>B x 1 x 128 x 800"] --> UP["Bilinear Upsample up=2<br/>B x 1 x 256 x 1600"]
    UP --> PAD["Reflect Pad to Mult of 32<br/>B x 1 x 256 x 1600 (pad 0x0)"]

    subgraph ENC["ResNet34 Encoder (21,278,400 params)"]
        E0["Stem: Conv 7x7 s2 + BN + ReLU<br/>B x 64 x 128 x 800"]
        E1["MaxPool 3x3 s2 + Layer1 (3 blocks)<br/>B x 64 x 64 x 400"]
        E2["Layer2 (4 blocks, stride 2)<br/>B x 128 x 32 x 200"]
        E3["Layer3 (6 blocks, stride 2)<br/>B x 256 x 16 x 100"]
        E4["Layer4 (3 blocks, stride 2)<br/>B x 512 x 8 x 50"]
        E0 --> E1 --> E2 --> E3 --> E4
    end

    PAD --> E0

    subgraph AUX["Auxiliary Presence Head (2,052 params)"]
        GMP["Global Max Pool (AdaptiveMaxPool2d 1x1)<br/>B x 512"]
        DROP["Dropout p=0.2"]
        FC["Linear 512 to 4<br/>Presence Logits: B x 4"]
        GMP --> DROP --> FC
    end

    E4 --> GMP

    subgraph DEC["U-Net Decoder with scSE Attention (3,265,543 params)"]
        D0["Block 0: Upsample + Concat E3 (768 ch)<br/>scSE1 -> 2x Conv3x3 -> scSE2 -> B x 256 x 16 x 100"]
        D1["Block 1: Upsample + Concat E2 (384 ch)<br/>scSE1 -> 2x Conv3x3 -> scSE2 -> B x 128 x 32 x 200"]
        D2["Block 2: Upsample + Concat E1 (192 ch)<br/>scSE1 -> 2x Conv3x3 -> scSE2 -> B x 64 x 64 x 400"]
        D3["Block 3: Upsample + Concat E0 (128 ch)<br/>scSE1 -> 2x Conv3x3 -> scSE2 -> B x 32 x 128 x 800"]
        D4["Block 4: Upsample (32 ch, no skip)<br/>scSE1 -> 2x Conv3x3 -> scSE2 -> B x 16 x 256 x 1600"]
        D0 --> D1 --> D2 --> D3 --> D4
    end

    E4 --> D0
    E3 -.->|"Skip 256 ch"| D0
    E2 -.->|"Skip 128 ch"| D1
    E1 -.->|"Skip 64 ch"| D2
    E0 -.->|"Skip 64 ch"| D3

    D4 --> HEAD["Segmentation Head: Conv 3x3 (16 to 4)<br/>B x 4 x 256 x 1600 (580 params)"]
    HEAD --> CROP["Crop Pad + Area Downsample to Original<br/>Mask Logits: B x 4 x 128 x 800"]
```

---

## scSE Attention Module Detail

Each decoder block wraps its two `3x3` Conv-BN-ReLU layers with an `scSE` module before (`attention1`) and after (`attention2`) feature refinement:

```mermaid
flowchart LR
    X["Feature Map F<br/>C x H x W"] --> CSE["cSE Branch<br/>AvgPool -> Conv 1x1 (C to C/16)<br/>ReLU -> Conv 1x1 (C/16 to C) -> Sigmoid"]
    X --> SSE["sSE Branch<br/>Conv 1x1 (C to 1) -> Sigmoid"]
    CSE -->|"Channel Scale"| MUL1["F * Mc"]
    SSE -->|"Spatial Scale"| MUL2["F * Ms"]
    MUL1 --> ADD["Elementwise Add<br/>F_scSE = F*Mc + F*Ms"]
    MUL2 --> ADD
```

Verified reduction channel widths in `unet_r34_fold0.pt`:
* `decoder.blocks.0`: `attention1` on `768` ch (`cSE` bottleneck `48`), `attention2` on `256` ch (`cSE` bottleneck `16`)
* `decoder.blocks.1`: `attention1` on `384` ch (`24`), `attention2` on `128` ch (`8`)
* `decoder.blocks.2`: `attention1` on `192` ch (`12`), `attention2` on `64` ch (`4`)
* `decoder.blocks.3`: `attention1` on `128` ch (`8`), `attention2` on `32` ch (`2`)
* `decoder.blocks.4`: `attention1` on `32` ch (`2`), `attention2` on `16` ch (`1`)

---

## Why `up=2` Is Used

ResNet34 downsamples spatial dimensions by `32x`. At native `128 x 800` input resolution, the bottleneck (`layer4`) has spatial size `4 x 25`. Bilinearly upscaling inputs by `2x` (`256 x 1600`) expands the bottleneck to `8 x 50` and keeps decoder skip resolutions finer (`128 x 800` at `decoder.blocks.3`, `256 x 1600` at `decoder.blocks.4`), which improves boundary localization on narrow industrial defects (`defect_a` median area `472 px`, `defect_b` median area `620 px`) before area-downsampling logits back to `128 x 800`.
