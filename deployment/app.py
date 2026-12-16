"""SurfaceGuard AI: Gradio app for industrial surface defect segmentation.

Loads the U-Net ResNet34 fold checkpoints and the tuned post-processing
(params.json) written by the training notebook, and segments four defect
types in an uploaded grayscale surface image.
"""
import json
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import spaces
import os
import torch.nn.functional as F

ROOT = Path(__file__).parent
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {"defect_a": (228, 26, 28), "defect_b": (55, 126, 184),
          "defect_c": (77, 175, 74), "defect_d": (255, 127, 0)}
H0, W0 = 128, 800
MEAN, STD = 0.449, 0.226
DEVICE = "cuda" if os.environ.get("SPACE_ID") or torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, torch.get_num_threads()))


def to_device(m):
    """Move to the GPU when one is attached (ZeroGPU); fall back to CPU (CPU Basic, local)."""
    global DEVICE
    try:
        return m.to(DEVICE)
    except Exception:
        DEVICE = "cpu"
        return m.to("cpu")


def build_model(arch, encoder):
    kw = dict(in_channels=1, classes=len(DEFECTS), encoder_weights=None,
              aux_params=dict(pooling="max", dropout=0.2, classes=len(DEFECTS)))
    if arch == "Unet":
        kw["decoder_attention_type"] = "scse"
    return getattr(smp, arch)(encoder_name=encoder, **kw)


def load_models():
    errors = []
    # Prefer a fully calibrated ensemble; allow a calibrated fold-0 fallback.
    for filename in ("params_2model.json", "params.json", "params_1model.json"):
        try:
            info = json.loads((ROOT / filename).read_text())
            if not info["models"]:
                raise ValueError("No models in calibration file")
            for name in info["models"]:
                if not (ROOT / f"{name}.pt").is_file():
                    raise FileNotFoundError(f"{name}.pt")
            models = []
            for name in info["models"]:
                ck = torch.load(ROOT / f"{name}.pt", map_location="cpu", weights_only=True)
                m = build_model(ck["arch"], ck["encoder"])
                m.load_state_dict(ck["state"])
                m.up = ck["up"]
                models.append(to_device(m).eval())
            return models, info["params"], info
        except Exception as e:
            errors.append(f"{filename}: {e}")
    raise RuntimeError("; ".join(errors))

try:
    MODELS, PARAMS, INFO = load_models()
    LOAD_ERROR = None
except Exception as e:
    MODELS, PARAMS, INFO, LOAD_ERROR = [], {}, {}, repr(e)

SINGLE_PARAMS = PARAMS if len(MODELS) == 1 else None
if len(MODELS) > 1:
    try:
        single_info = json.loads((ROOT / "params_1model.json").read_text())
        if single_info["models"] == INFO["models"][:1]:
            SINGLE_PARAMS = single_info["params"]
    except (OSError, ValueError, KeyError, TypeError):
        pass


def net_forward(model, x):
    h, w = x.shape[-2:]
    if model.up != 1:
        x = F.interpolate(x, scale_factor=model.up, mode="bilinear", align_corners=False)
    H, W = x.shape[-2:]
    ph, pw = (-H) % 32, (-W) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    seg, cls = model(x)
    seg = seg[..., :H, :W]
    if model.up != 1:
        seg = F.interpolate(seg, size=(h, w), mode="area")
    return seg, cls


@torch.no_grad()
def predict_probs(x, models, tta):
    flips = [None] + ([[3], [2], [2, 3]] if tta else [])
    seg_sum, cls_sum, n = 0, 0, 0
    for m in models:
        for dims in flips:
            s, c = net_forward(m, x if dims is None else x.flip(dims))
            s, c = s.sigmoid(), c.sigmoid()
            seg_sum = seg_sum + (s if dims is None else s.flip(dims))
            cls_sum = cls_sum + c
            n += 1
    return (seg_sum / n)[0].cpu().numpy(), (cls_sum / n)[0].cpu().numpy()


def rle_encode(mask):
    p = np.concatenate([[0], mask.astype(np.uint8).flatten(order="F"), [0]])
    runs = np.where(p[1:] != p[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def overlay(gray, masks):
    rgb = np.repeat(gray[..., None], 3, 2).astype(np.float32)
    for d, m in masks.items():
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(COLORS[d], np.float32)
    return rgb.astype(np.uint8)


def prepare(image):
    """Any uploaded image -> grayscale uint8 at 128 x 800 (the training size)."""
    img = np.asarray(image)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY)
    note = ""
    if img.shape != (H0, W0):
        note = f"Input {img.shape[1]}×{img.shape[0]} was resized to {W0}×{H0}, the training size. "
        img = cv2.resize(img, (W0, H0), interpolation=cv2.INTER_AREA)
    return img, note


@spaces.GPU(duration=60)
def segment(image, use_tta, use_both_folds):
    if LOAD_ERROR:
        raise gr.Error(f"Model files could not be loaded: {LOAD_ERROR}")
    if image is None:
        raise gr.Error("Upload an image first.")
    t0 = time.time()
    gray, note = prepare(image)
    x = torch.from_numpy(((gray.astype(np.float32) / 255.0 - MEAN) / STD)[None, None]).to(DEVICE)
    models = MODELS if use_both_folds or SINGLE_PARAMS is None else MODELS[:1]
    params = PARAMS if len(models) > 1 else (SINGLE_PARAMS or PARAMS)
    probs, presence = predict_probs(x, models, use_tta)

    masks, rows = {}, []
    for c, d in enumerate(DEFECTS):
        p = params[d]
        m = probs[c] > p["thr"]
        found = presence[c] >= p["cls_thr"] and m.sum() >= p["min_area"]
        if found:
            masks[d] = m
        rows.append({"defect": d, "detected": "yes" if found else "no",
                     "area (px)": int(m.sum()) if found else 0,
                     "area (%)": round(100 * m.sum() / m.size, 2) if found else 0.0,
                     "presence prob.": round(float(presence[c]), 3),
                     "max pixel prob.": round(float(probs[c].max()), 3)})

    table = pd.DataFrame(rows)
    rle = {d: rle_encode(masks[d]) if d in masks else "" for d in DEFECTS}
    found = ", ".join(masks) or "no defect"
    views = len(models) * (4 if use_tta else 1)
    summary = (f"**Result:** {found}. {note}Inference: {len(models)} model(s) × "
               f"{4 if use_tta else 1} view(s) = {views} forward passes in {time.time() - t0:.2f} s on {DEVICE.upper()}.")
    return overlay(gray, masks), summary, table, rle


ABOUT = """
**SurfaceGuard AI** segments four industrial surface defect types in 128 × 800 grayscale images.

**Model:** U-Net with an ImageNet-pretrained ResNet34 encoder and scSE attention, trained on two
cross-validation folds and ensembled. Each class has its own pixel threshold, minimum mask area and
presence-probability gate, tuned on out-of-fold validation data. Optional 4-view flip test-time augmentation.

**Colours:** <span style="color:#e41a1c">defect_a</span> ·
<span style="color:#377eb8">defect_b</span> ·
<span style="color:#4daf4a">defect_c</span> ·
<span style="color:#ff7f00">defect_d</span>

Project by Yash Raj (23f2004827) · IIT Madras BS, DL & GenAI Project
"""

with gr.Blocks(title="SurfaceGuard AI") as demo:
    gr.Markdown("# SurfaceGuard AI: Industrial Surface Defect Segmentation")
    gr.Markdown(ABOUT)
    if not LOAD_ERROR:
        gr.Markdown(f"Loaded {len(MODELS)} trained checkpoint(s). For best consistency with calibration, keep test-time augmentation enabled.")
    if LOAD_ERROR:
        gr.Markdown(f"⚠️ **Model files missing:** `{LOAD_ERROR}`. Upload the checkpoints and params.json to the Space.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Surface image (grayscale, 128 × 800 recommended)", type="numpy", height=200)
            tta = gr.Checkbox(value=True, label="Test-time augmentation (4 views; calibrated default)")
            both = gr.Checkbox(value=len(MODELS) > 1, interactive=len(MODELS) > 1 and SINGLE_PARAMS is not None, label="Use both fold models (ensemble)")
            btn = gr.Button("Detect defects", variant="primary")
        with gr.Column(scale=2):
            out_img = gr.Image(label="Predicted defect masks", height=200)
            out_md = gr.Markdown()
            out_tab = gr.Dataframe(label="Per-class result", interactive=False,
                                   headers=["defect", "detected", "area (px)", "area (%)", "presence prob.", "max pixel prob."])
            with gr.Accordion("RLE output (competition format)", open=False):
                out_rle = gr.JSON(label="mask_rle for all four defect classes")
    examples = sorted((ROOT / "examples").glob("*.jpg")) if (ROOT / "examples").exists() else []
    if examples:
        gr.Examples([[str(p)] for p in examples], inputs=[inp], label="Example images")
    btn.click(segment, inputs=[inp, tta, both], outputs=[out_img, out_md, out_tab, out_rle])

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
