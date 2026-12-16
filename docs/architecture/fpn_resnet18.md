# Architecture: Feature Pyramid Network with ResNet18 Encoder (`FPN`)

**Model identifier:** `fpn_r18` (`FPN_resnet18_up1` in the 2026-11-30 comparison)  
**Source implementation:** `src/surfaceguard/models.py` (`build_model`, `net_forward` via `segmentation_models_pytorch.FPN`)  
**Verified parameter count:** **13,043,400 parameters** (`build_model("FPN", "resnet18", ...)`, `up=1`; 13.04 M in the technical report)

---

## Summary Specification

| Component | Configuration | Notes |
|---|---|---|
| Input wrapper (`net_forward`) | Native resolution (`up=1`), reflect-pad to multiple of 32 (`0` pad for `128x800`) | Fastest pretrained baseline (`~4 min/epoch` on Tesla T4 in 2026-11-30 run) |
| Encoder (`smp.FPN` backbone) | ResNet18, ImageNet pretrained (`in_channels=1`) | Extracts multi-scale features `C2` (`1/4`), `C3` (`1/8`), `C4` (`1/16`), `C5` (`1/32`) |
| FPN Decoder | Top-down pathway with lateral `1x1` projections (`256` pyramid channels) + `P2..P5` segmentation blocks (`128` channels) merged by elementwise sum (smp default `merge_policy="add"`) | Fuses coarse semantic context with fine spatial detail |
| Segmentation head | `Conv2d` projection to `4` mask logits + `4x` upsample to `128 x 800` | Outputs `B x 4 x 128 x 800` |
| Auxiliary presence head | Global Max Pooling on `C5` (`512` ch) -> Dropout (`p=0.2`) -> `Linear(512, 4)` | Outputs `B x 4` presence logits |

---

## Architecture Diagram

```mermaid
flowchart TB
    IN["Input Grayscale Tensor<br/>B x 1 x 128 x 800 (up=1, pad 0x0)"]

    subgraph ENC["ResNet18 Encoder (ImageNet Pretrained)"]
        STEM["Stem: Conv 7x7 s2 + BN + ReLU<br/>B x 64 x 64 x 400 (1/2)"]
        C2["MaxPool + Layer1 (2 blocks)<br/>B x 64 x 32 x 200 (C2, 1/4)"]
        C3["Layer2 (2 blocks, stride 2)<br/>B x 128 x 16 x 100 (C3, 1/8)"]
        C4["Layer3 (2 blocks, stride 2)<br/>B x 256 x 8 x 50 (C4, 1/16)"]
        C5["Layer4 (2 blocks, stride 2)<br/>B x 512 x 4 x 25 (C5, 1/32)"]
        STEM --> C2 --> C3 --> C4 --> C5
    end

    IN --> STEM

    subgraph AUX["Auxiliary Presence Head"]
        GMP["Global Max Pool (B x 512)"]
        DROP["Dropout p=0.2"]
        FC["Linear 512 to 4<br/>Presence Logits: B x 4"]
        GMP --> DROP --> FC
    end

    C5 --> GMP

    subgraph FPN["FPN Top-Down Pyramid & Multi-Scale Fusion"]
        P5["P5: 1x1 Lateral C5 -> 256 ch<br/>B x 256 x 4 x 25"]
        P4["P4: Upsample P5 + 1x1 Lateral C4<br/>B x 256 x 8 x 50"]
        P3["P3: Upsample P4 + 1x1 Lateral C3<br/>B x 256 x 16 x 100"]
        P2["P2: Upsample P3 + 1x1 Lateral C2<br/>B x 256 x 32 x 200"]
        P5 --> P4 --> P3 --> P2

        S5["SegBlock P5 (3x Conv-GN-ReLU + 8x Up)<br/>B x 128 x 32 x 200"]
        S4["SegBlock P4 (2x Conv-GN-ReLU + 4x Up)<br/>B x 128 x 32 x 200"]
        S3["SegBlock P3 (1x Conv-GN-ReLU + 2x Up)<br/>B x 128 x 32 x 200"]
        S2["SegBlock P2 (1x Conv-GN-ReLU)<br/>B x 128 x 32 x 200"]

        P5 --> S5
        P4 --> S4
        P3 --> S3
        P2 --> S2

        MERGE["Merge (Elementwise Sum, 128 ch)<br/>B x 128 x 32 x 200"]
        S5 --> MERGE
        S4 --> MERGE
        S3 --> MERGE
        S2 --> MERGE
    end

    C5 -.->|"Lateral"| P5
    C4 -.->|"Lateral"| P4
    C3 -.->|"Lateral"| P3
    C2 -.->|"Lateral"| P2

    MERGE --> HEAD["Segmentation Head: Conv + 4x Bilinear Upsample<br/>Mask Logits: B x 4 x 128 x 800"]
```

---

## Comparative Trade-Off (2026-11-30 Holdout, 1,140 Images)

From `experiments/2026-11-30_three_model_comparison/model_comparison_holdout.csv`:

| Metric | FPN ResNet18 (`up=1`, 3 ep) | U-Net ResNet34 (`up=2`, 8 ep) | ScratchUNet (`up=1`, 5 ep) |
|---|---|---|---|
| Weighted proxy score | 0.6406 | **0.6504** | 0.4666 |
| Foreground Dice | 0.5084 | **0.5154** | 0.2858 |
| Macro pixel F1 | 0.4312 | **0.4854** | 0.1329 |
| `defect_a` pixel F1 | 0.3484 | **0.4084** | 0.0898 |
| `defect_b` pixel F1 | 0.1550 | **0.3108** | 0.0750 |
| `defect_c` pixel F1 | 0.5826 | **0.6292** | 0.1690 |
| `defect_d` pixel F1 | **0.6390** | 0.5934 | 0.1979 |

FPN ResNet18 runs ~`6.5x` faster per epoch than `Unet_resnet34_up2` (`~3.7 min/ep` vs `~20.8 min/ep` in `history.json`), and outperforms U-Net ResNet34 on large-area `defect_d` (`median area 5,143 px`), while trailing on small/rare defects (`defect_a`, `defect_b`) where `2x` input upscaling and scSE skip-connections provide finer spatial resolution.
