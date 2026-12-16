# Architecture: Custom Scratch U-Net (`ScratchUNet`)

**Model identifier:** `scratch_unet` (`ScratchUNet_custom_up1` in the 2026-11-30 comparison)  
**Source implementation:** `src/surfaceguard/models.py` (`ScratchUNet`, `conv_block`, `net_forward`)  
**Verified parameter count:** **488,280 parameters** (random initialization, `up=1`)

---

## Summary Specification

| Component | Layers & Channels | Output Shape (for `B x 1 x 128 x 800`) | Verified Params |
|---|---|---|---|
| Input wrapper (`net_forward`) | Native resolution (`up=1`), reflect-pad to multiple of 32 (`0` pad) | `B x 1 x 128 x 800` | — |
| `encoder[0]` | `conv_block(1, 16)`: 2x (`Conv2d 3x3 s1 p1 bias=False` -> `BN` -> `ReLU`) | `B x 16 x 128 x 800` (skip 0), then `MaxPool2d(2)` -> `64 x 400` | 2,512 |
| `encoder[1]` | `conv_block(16, 32)` | `B x 32 x 64 x 400` (skip 1), then `MaxPool2d(2)` -> `32 x 200` | 13,952 |
| `encoder[2]` | `conv_block(32, 64)` | `B x 64 x 32 x 200` (skip 2), then `MaxPool2d(2)` -> `16 x 100` | 55,552 |
| `encoder[3]` | `conv_block(64, 128)` (bottleneck, no pooling after) | `B x 128 x 16 x 100` | 221,696 |
| **Encoder Subtotal** | **4 levels (`16 -> 32 -> 64 -> 128`)** | — | **293,712** |
| `presence` head | `x.amax((2, 3))` global max pool (`B x 128`) -> `Linear(128, 4)` | `B x 4` presence logits | 516 |
| `decoder[0]` | Bilinear upsample `16x100 -> 32x200` + concat `skip[2]` (`128+64=192`) -> `conv_block(192, 64)` | `B x 64 x 32 x 200` | 147,712 |
| `decoder[1]` | Bilinear upsample `32x200 -> 64x400` + concat `skip[1]` (`64+32=96`) -> `conv_block(96, 32)` | `B x 32 x 64 x 400` | 36,992 |
| `decoder[2]` | Bilinear upsample `64x400 -> 128x800` + concat `skip[0]` (`32+16=48`) -> `conv_block(48, 16)` | `B x 16 x 128 x 800` | 9,280 |
| **Decoder Subtotal** | **3 bilinear-upsample + concat blocks** | — | **193,984** |
| `head` | `Conv2d(16, 4, kernel_size=1)` | `B x 4 x 128 x 800` mask logits | 68 |
| **Total** | **Lightweight from-scratch baseline** | `(B, 4, 128, 800)` + `(B, 4)` | **488,280** |

---

## Architecture Diagram

```mermaid
flowchart TB
    IN["Input Grayscale Tensor<br/>B x 1 x 128 x 800 (up=1, pad 0x0)"]

    subgraph ENC["4-Level Custom Encoder (293,712 params)"]
        E0["encoder[0]: conv_block(1 -> 16)<br/>B x 16 x 128 x 800 (2,512 params)"]
        P0["MaxPool2d(2) -> B x 16 x 64 x 400"]
        E1["encoder[1]: conv_block(16 -> 32)<br/>B x 32 x 64 x 400 (13,952 params)"]
        P1["MaxPool2d(2) -> B x 32 x 32 x 200"]
        E2["encoder[2]: conv_block(32 -> 64)<br/>B x 64 x 32 x 200 (55,552 params)"]
        P2["MaxPool2d(2) -> B x 64 x 16 x 100"]
        E3["encoder[3]: conv_block(64 -> 128) Bottleneck<br/>B x 128 x 16 x 100 (221,696 params)"]
        E0 --> P0 --> E1 --> P1 --> E2 --> P2 --> E3
    end

    IN --> E0

    subgraph AUX["Auxiliary Presence Head (516 params)"]
        AMP["Global Max Pool: x.amax(dim=(2,3))<br/>B x 128"]
        LIN["Linear(128 -> 4)<br/>Presence Logits: B x 4"]
        AMP --> LIN
    end

    E3 --> AMP

    subgraph DEC["3-Stage Bilinear Decoder (193,984 params)"]
        D0["Bilinear Up (32x200) + Concat E2 (192 ch)<br/>decoder[0]: conv_block(192 -> 64) (147,712 params)"]
        D1["Bilinear Up (64x400) + Concat E1 (96 ch)<br/>decoder[1]: conv_block(96 -> 32) (36,992 params)"]
        D2["Bilinear Up (128x800) + Concat E0 (48 ch)<br/>decoder[2]: conv_block(48 -> 16) (9,280 params)"]
        D0 --> D1 --> D2
    end

    E3 --> D0
    E2 -.->|"Skip 64 ch"| D0
    E1 -.->|"Skip 32 ch"| D1
    E0 -.->|"Skip 16 ch"| D2

    D2 --> HEAD["1x1 Conv2d(16 -> 4) (68 params)<br/>Mask Logits: B x 4 x 128 x 800"]
```

---

## Inside `conv_block(cin, cout)`

```mermaid
flowchart LR
    X["Input (cin)"] --> C1["Conv2d 3x3 p=1 bias=False"] --> B1["BatchNorm2d(cout)"] --> R1["ReLU(inplace)"]
    R1 --> C2["Conv2d 3x3 p=1 bias=False"] --> B2["BatchNorm2d(cout)"] --> R2["ReLU(inplace) -> Output (cout)"]
```

## Design Notes vs. Pretrained Baselines

* **No ImageNet pretraining & ~50x fewer parameters:** `488,280` parameters vs. `24,546,575` for `Unet_resnet34_up2` and `13.04 M` for `FPN_resnet18_up1`.
* **Uniform learning rate:** Uses `2 * CFG.lr` (`6e-4`) across both encoder and decoder rather than differential encoder/decoder rates (`src/surfaceguard/train.py`, `train_job`: `lrs = [cfg.lr * 2, cfg.lr * 2]` when not pretrained).
* **Observed behavior:** Converges fast per epoch (`~4.4 min/epoch` on Tesla T4), but plateaus at `0.4666` holdout proxy (`0.2858` foreground Dice, `0.1329` macro pixel F1), demonstrating the value of ImageNet-pretrained backbones on limited rare-class supervision.
