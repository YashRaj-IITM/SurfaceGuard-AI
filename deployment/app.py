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


# ---------------------------------------------------------------------------------------------
# Inspection workstation interface.
#
# Everything above this line is the inference pipeline and is not changed by the interface.
# `segment` remains the only public API endpoint (/segment: image, use_tta, use_both_folds ->
# overlay image, summary, per-class table, RLE) and returns exactly what it returned before.
#
# The workstation views are built only from segment's own outputs: the exact binary masks are
# decoded from its RLE strings, and the grayscale analysis strip comes from the same `prepare`
# function segment uses. Changing a display control re-renders those stored arrays and never
# runs the model again. Inspection state is kept per browser session in gr.State.
# ---------------------------------------------------------------------------------------------
import base64  # noqa: E402
import html  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402

HEX = {d: "#%02X%02X%02X" % COLORS[d] for d in DEFECTS}
ENSEMBLE_SELECTABLE = len(MODELS) > 1 and SINGLE_PARAMS is not None
CANVAS = (9, 14, 17)  # inspection canvas colour (#090E11), RGB
REPO = "https://github.com/YashRaj-IITM/SurfaceGuard-AI"
NO_DETECTION = "No defect regions met the configured detection criteria."
PROTOTYPE_NOTE = "Research prototype. Not validated on a production line."
VIEWS = ["Overlay", "Mask only", "Original"]

# Proportion of positive out-of-fold examples whose predicted mask had zero overlap with the
# annotated mask (pooled 2-fold OOF, final run, experiments/2026-12-10_final_two_fold_run/
# oof_dice_zero_rate_pct.json). Historical rates, not properties of the current image.
ZERO_DICE_PCT = {"defect_a": 30.9, "defect_b": 34.9, "defect_c": 8.0, "defect_d": 8.2}

# Non-colour cue per class: hatch direction, used in mask-only view and in the swatches.
HATCH = {"defect_a": "diag", "defect_b": "anti", "defect_c": "horiz", "defect_d": "vert"}

MARK_SVG = """<svg class="sg-mark" viewBox="0 0 48 28" width="44" height="26" aria-hidden="true" focusable="false">
  <rect x="1" y="6" width="46" height="14" fill="none" stroke="currentColor" stroke-width="1.6"/>
  <path d="M17 6 L19.5 9.2 L18 12.4 L21.6 14.8 L20.4 20 L29.2 20 L28 16.4 L31.4 13.2 L28.8 9.6 L30 6 Z" fill="#D5AD70"/>
  <path d="M24 1.5 V24.5" stroke="currentColor" stroke-width="1" stroke-dasharray="1.5 1.5"/>
  <path d="M1 22.5 V26 M12.5 23.5 V26 M24 22.5 V26 M35.5 23.5 V26 M47 22.5 V26" stroke="currentColor" stroke-width="1"/>
</svg>"""

FAVICON = ("<link rel=\"icon\" href=\"data:image/svg+xml,"
           "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
           "%3Crect width='32' height='32' fill='%2311171B'/%3E"
           "%3Crect x='3' y='10' width='26' height='10' fill='none' stroke='%23EDF1F2' stroke-width='1.6'/%3E"
           "%3Cpath d='M12 10l2 3-1 3 3 1-1 3h6l-1-3 2-3-2-2 1-2z' fill='%23D5AD70'/%3E%3C/svg%3E\">")


# ----------------------------------------------------------------------------- pure helpers
def rle_decode(rle, height=H0, width=W0):
    """Exact inverse of rle_encode: 1-indexed start/length pairs, column-major."""
    mask = np.zeros(height * width, dtype=bool)
    if rle:
        nums = np.asarray(rle.split(), dtype=np.int64)
        for start, length in zip(nums[0::2] - 1, nums[1::2]):
            mask[start:start + length] = True
    return mask.reshape((width, height)).T


def parse_summary(summary):
    """Read the measured run facts from segment's summary sentence (never estimated)."""
    s = summary or ""
    run = re.search(r"Inference: (\d+) model\(s\) × (\d+) view\(s\) = (\d+) forward passes in ([\d.]+) s on (\w+)", s)
    out = {"resize_note": "", "models": None, "views": None, "passes": None, "seconds": None, "device": None}
    note = re.search(r"(Input \S+ was resized to \S+, the training size\.)", s)
    if note:
        out["resize_note"] = note.group(1)
    if run:
        out.update(models=int(run.group(1)), views=int(run.group(2)), passes=int(run.group(3)),
                   seconds=float(run.group(4)), device=run.group(5))
    return out


def _passes(use_tta, use_both_folds):
    """Forward passes `segment` will run for these settings (same model selection rule as segment)."""
    n_models = len(MODELS) if use_both_folds or SINGLE_PARAMS is None else min(1, len(MODELS))
    return n_models, n_models * (4 if use_tta else 1)


def describe_input(image):
    """Facts about an uploaded image and what prepare() will do to it."""
    if image is None:
        return None
    img = np.asarray(image)
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    colour = False
    if img.ndim == 3 and channels >= 3:
        rgb = img[..., :3].astype(np.int16)
        colour = bool(np.abs(rgb[..., 0] - rgb[..., 1]).max() or np.abs(rgb[..., 1] - rgb[..., 2]).max())
    aspect = w / h if h else 0
    return {"w": int(w), "h": int(h), "channels": int(channels), "colour": colour, "alpha": channels == 4,
            "resized": (h, w) != (H0, W0), "aspect": aspect, "aspect_changes": abs(aspect - W0 / H0) > 0.01}


def _hatch(kind, h, w, period=8, width=2):
    yy, xx = np.mgrid[:h, :w]
    v = {"diag": xx + yy, "anti": xx - yy, "horiz": yy, "vert": xx}[kind]
    return (v % period) < width


def render_strip(gray, masks, view="Overlay", opacity=35, contours=True, scale=2):
    """RGB rendering of the analysis strip. `masks` are the exact binary masks; nothing is estimated."""
    g = cv2.resize(gray, (gray.shape[1] * scale, gray.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    if view == "Original" or not masks:
        return np.repeat(g[..., None], 3, 2)
    big = {d: cv2.resize(m.astype(np.uint8), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
           for d, m in masks.items()}
    if view == "Mask only":
        rgb = np.empty(g.shape + (3,), np.float32)
        rgb[:] = CANVAS
        for d, m in big.items():
            col = np.array(COLORS[d], np.float32)
            rgb[m] = 0.55 * rgb[m] + 0.45 * col
            hatch = m & _hatch(HATCH[d], *m.shape)
            rgb[hatch] = col
    else:
        a = max(0.0, min(1.0, float(opacity) / 100.0))
        rgb = np.repeat(g[..., None], 3, 2).astype(np.float32)
        for d, m in big.items():
            rgb[m] = (1 - a) * rgb[m] + a * np.array(COLORS[d], np.float32)
    rgb = rgb.astype(np.uint8)
    if contours:
        for d, m in big.items():
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, (8, 10, 12), 4)                 # dark halo for any background
            cv2.drawContours(rgb, cs, -1, tuple(int(c) for c in COLORS[d]), 2)
    return rgb


def _data_uri(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def label_anchors(masks):
    """Top-left of each class's largest connected region, in analysis-grid pixels."""
    anchors = {}
    for d, m in masks.items():
        n, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        if n > 1:
            i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            anchors[d] = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]))
    return anchors


def union_area(masks):
    if not masks:
        return 0
    return int(np.logical_or.reduce([m for m in masks.values()]).sum())


# ----------------------------------------------------------------------------- HTML builders
def _swatch(d, size=14):
    pat = {"diag": "M-1,1 l2,-2 M0,8 l8,-8 M7,9 l2,-2", "anti": "M-1,7 l2,2 M0,0 l8,8 M7,-1 l2,2",
           "horiz": "M0,4 h8", "vert": "M4,0 v8"}[HATCH[d]]
    pid = f"sgp-{d}-{size}"
    return (f'<svg class="sg-sw" width="{size}" height="{size}" viewBox="0 0 {size} {size}" aria-hidden="true">'
            f'<defs><pattern id="{pid}" width="8" height="8" patternUnits="userSpaceOnUse">'
            f'<rect width="8" height="8" fill="{HEX[d]}" fill-opacity="0.45"/>'
            f'<path d="{pat}" stroke="{HEX[d]}" stroke-width="2"/></pattern></defs>'
            f'<rect x="0.5" y="0.5" width="{size - 1}" height="{size - 1}" fill="url(#{pid})" stroke="{HEX[d]}"/></svg>')


def runtime_html():
    if LOAD_ERROR:
        return ('<div class="sg-status sg-status--err" role="status"><span class="sg-dot" aria-hidden="true"></span>'
                '<span><b>Models unavailable</b><small>Inspection is disabled on this server</small></span></div>')
    kind = f"{len(MODELS)}-fold ensemble" if len(MODELS) > 1 else "single fold-0 model"
    device = "GPU" if DEVICE == "cuda" else "CPU"
    return ('<div class="sg-status sg-status--ok" role="status"><span class="sg-dot" aria-hidden="true"></span>'
            f'<span><b>Models ready</b><small>{kind} on {device}</small></span></div>')


HEADER = f"""
<header class="sg-header">
  <div class="sg-brand">{MARK_SVG}
    <div><h1 class="sg-word">SurfaceGuard <span>AI</span></h1>
    <p class="sg-tag">Inspect. Localize. Verify.</p></div>
  </div>
  <p class="sg-desc">Pixel-level segmentation of four surface defect classes in grayscale strips</p>
  {runtime_html()}
</header>
"""

LOAD_NOTICE = ("" if not LOAD_ERROR else
               '<div class="sg-notice" role="alert"><b>Model files could not be loaded.</b> Place the fold checkpoints '
               "(<code>unet_r34_fold*.pt</code>) and the matching <code>params*.json</code> next to <code>app.py</code>. "
               f"Loader report: <code>{html.escape(LOAD_ERROR)}</code></div>")


def input_info_html(image=None):
    if LOAD_ERROR:
        return '<div class="sg-info sg-info--err">Inspection is unavailable until the model files are loaded.</div>'
    info = describe_input(image)
    if info is None:
        return ('<div class="sg-info"><p>Upload a PNG or JPEG surface strip. The analysis grid is '
                '<b class="sg-num">800 × 128</b> px (width × height), grayscale.</p></div>')
    notes, warn = [], False
    dims = f'<b class="sg-num">{info["w"]} × {info["h"]}</b> px'
    kind = "colour" if info["colour"] else ("grayscale" if info["channels"] == 1 else "grayscale stored as RGB")
    if not info["resized"]:
        notes.append("Matches the 800 × 128 analysis grid; no resizing.")
    elif info["aspect_changes"]:
        warn = True
        notes.append(f"Will be resized to 800 × 128. The aspect ratio changes from {info['aspect']:.2f} : 1 "
                     "to 6.25 : 1, which distorts geometry.")
    else:
        notes.append("Will be resized to 800 × 128 (same 6.25 : 1 aspect ratio).")
    if info["colour"]:
        warn = True
        notes.append("Colour channels differ and will be converted to grayscale.")
    if info["alpha"]:
        notes.append("The alpha channel is ignored.")
    items = "".join(f"<li>{html.escape(n)}</li>" for n in notes)
    return (f'<div class="sg-info{" sg-info--warn" if warn else ""}"><p>Uploaded {dims}, {kind}.</p>'
            f"<ul>{items}</ul></div>")


def _metric(label, value, sub=""):
    return (f'<div class="sg-metric"><span class="sg-metric-label">{label}</span>'
            f'<span class="sg-metric-value sg-num">{value}</span>'
            f'{f"<span class=sg-metric-sub>{sub}</span>" if sub else ""}</div>')


def _guidance(detected=()):
    rows = "".join(
        f'<li{" class=sg-hl" if d in detected else ""}>{_swatch(d, 12)}<span class="sg-num sg-mono">{d}</span>'
        f'<span class="sg-num">{ZERO_DICE_PCT[d]:.1f} %</span></li>' for d in DEFECTS)
    return ('<details class="sg-guide" open><summary>Review guidance</summary>'
            "<p>Share of annotated defect examples (pooled out-of-fold validation, final training run) where the "
            "predicted region had <b>zero overlap</b> with the annotation:</p>"
            f'<ul class="sg-guide-list">{rows}</ul>'
            "<p>These are historical rates, not probabilities for this image or production miss rates. "
            "A result without detections does not establish that a surface is defect-free.</p></details>")


def outcome_html(kind, state=None, running=None, error=None):
    prototype = f'<p class="sg-proto" role="note">{PROTOTYPE_NOTE}</p>'
    if kind == "unavailable":
        body = '<h2 class="sg-out-title">Inspection unavailable</h2><p>The model checkpoints are not loaded on this server.</p>'
    elif kind == "idle":
        body = ('<h2 class="sg-out-title">No inspection yet</h2>'
                '<ol class="sg-steps"><li>Upload a surface strip, or choose an illustrative example.</li>'
                "<li>Run the inspection.</li><li>Examine the localized regions and the class results.</li></ol>")
    elif kind == "ready":
        body = ('<h2 class="sg-out-title">Ready to inspect</h2>'
                "<p>Run the inspection to localize defect regions in the uploaded strip.</p>")
    elif kind == "running":
        n_models, n = running
        body = ('<h2 class="sg-out-title">Inspecting…</h2>'
                f'<p>Running <span class="sg-num">{n}</span> forward pass{"es" if n != 1 else ""} '
                f'({n_models} model{"s" if n_models != 1 else ""}). On the shared GPU Space the first run can '
                "include queueing.</p>")
    elif kind == "error":
        body = ('<h2 class="sg-out-title">Inspection failed</h2>'
                "<p>No result was produced; the notification shows the error. If it reports a GPU quota or a GPU "
                "worker error, the free ZeroGPU allowance of the hosted Space was reached: sign in to Hugging Face, "
                "wait a few minutes and retry, or run the app locally (README, Deployment). No earlier or cached "
                "result is shown in its place.</p>")
    else:  # result
        hits, run = state["detected"], state["run"]
        total = H0 * W0
        if hits:
            title = f"{len(hits)} defect class{'es' if len(hits) > 1 else ''} detected"
            chips = "".join(f'<li>{_swatch(d)}<span class="sg-mono">{d}</span></li>' for d in hits)
            lead = f'<ul class="sg-chips" aria-label="Detected classes">{chips}</ul>'
        else:
            title, lead = NO_DETECTION, ""
        area = state["union_px"]
        area_label = "Affected area" + (" (union of classes)" if len(hits) > 1 else "")
        metrics = [_metric(area_label, f"{100 * area / total:.2f} %", f"{area:,} of {total:,} px"),
                   _metric("Classes detected", f"{len(hits)} of {len(DEFECTS)}")]
        if run["seconds"] is not None:
            metrics.append(_metric("Measured inference time", f"{run['seconds']:.2f} s", f"on {run['device']}"))
            metrics.append(_metric("Configuration", f"{run['models']} × {run['views']}",
                                   f"models × views = {run['passes']} pass{'' if run['passes'] == 1 else 'es'}"))
        note = f'<p class="sg-resize">{html.escape(run["resize_note"])}</p>' if run["resize_note"] else ""
        body = (f'<h2 class="sg-out-title{" sg-out-title--clear" if not hits else ""}">{title}</h2>{lead}'
                f'<div class="sg-metrics">{"".join(metrics)}</div>{note}')
        return (f'<section class="sg-outcome sg-outcome--{"hit" if hits else "clear"}" aria-live="polite">'
                f'<div class="sg-out-main">{body}{prototype}</div>{_guidance(hits)}</section>')
    return (f'<section class="sg-outcome sg-outcome--{kind}" aria-live="polite">'
            f'<div class="sg-out-main">{body}{prototype}</div>{_guidance()}</section>')


def _ruler():
    ticks = "".join(f'<line x1="{x}" x2="{x}" y1="{0 if x % 100 == 0 else (5 if x % 50 == 0 else 8)}" y2="12"/>'
                    for x in range(0, 801, 25))
    labels = "".join(f'<span style="left:{x / 8:.4f}%"{" class=sg-r-end" if x == 800 else ""}>{x}</span>'
                     for x in range(0, 801, 100))
    return (f'<div class="sg-ruler" aria-hidden="true"><svg viewBox="0 0 800 12" preserveAspectRatio="none">'
            f'<g stroke="currentColor" stroke-width="1" vector-effect="non-scaling-stroke">{ticks}</g></svg>'
            f'<div class="sg-ruler-labels sg-num">{labels}</div></div>')


def viewer_html(gray=None, state=None, view="Overlay", opacity=35, contours=True, labels=True, layout="Stacked"):
    lay = "sg-layout-side" if layout == "Side by side" else "sg-layout-stacked"
    if gray is None:
        return ('<div class="sg-viewer sg-viewer--empty"><div class="sg-empty-canvas">'
                "<p>The source strip and the predicted defect regions appear here, aligned on the same "
                "800 × 128 pixel grid.</p></div></div>")
    src = (f'<figure class="sg-fig"><figcaption>Source <span>model input, 800 × 128 grayscale</span></figcaption>'
           f'{_ruler()}<div class="sg-canvas"><img src="{_data_uri(np.repeat(gray[..., None], 3, 2))}" '
           f'alt="Source surface strip as analysed by the model, 800 by 128 pixels"></div></figure>')
    if state is None:
        pred = ('<figure class="sg-fig"><figcaption>Prediction <span>not run yet</span></figcaption>'
                f'{_ruler()}<div class="sg-canvas sg-canvas--pending"><p>Run the inspection to localize defect '
                "regions.</p></div></figure>")
    else:
        masks = state["masks"]
        rgb = render_strip(gray, masks, view, opacity, contours)
        if view == "Overlay":
            desc = f"overlay, {int(opacity)} % fill" + (", contours" if contours and masks else "")
        elif view == "Mask only":
            desc = "mask only, hatched by class" + (", contours" if contours and masks else "")
        else:
            desc = "original pixels, no masks"
        tags = ""
        if labels and masks and view != "Original":
            for d, (x, y) in label_anchors(masks).items():
                inside = " sg-label--in" if y < 24 else ""   # regions touching the top edge: label inside
                tags += (f'<span class="sg-label{inside}" style="left:{min(100 * x / W0, 88):.3f}%;'
                         f'top:{100 * y / H0:.3f}%;border-color:{HEX[d]}">{d}</span>')
        names = ", ".join(masks) or "no regions"
        pred = (f'<figure class="sg-fig"><figcaption>Prediction <span>{desc}</span></figcaption>{_ruler()}'
                f'<div class="sg-canvas"><img src="{_data_uri(rgb)}" alt="Predicted defect regions ({names}), {desc}">'
                f"{tags}</div></figure>")
    return f'<div class="sg-viewer {lay}">{src}{pred}</div>'


def class_rows_html(state=None):
    head = ('<div class="sg-crow sg-crow--head" role="row"><span role="columnheader">Class</span>'
            '<span role="columnheader">Status</span><span role="columnheader">Mask area</span>'
            '<span role="columnheader">Share of strip</span><span role="columnheader">Image-level score</span>'
            '<span role="columnheader">Peak pixel score</span><span role="columnheader">Criteria</span></div>')
    if state is None:
        legend = "".join(f'<li>{_swatch(d)}<span class="sg-mono">{d}</span></li>' for d in DEFECTS)
        return ('<div class="sg-classes sg-classes--empty"><p>Per-class measurements appear after an inspection. '
                f'Class colours and hatch patterns:</p><ul class="sg-chips">{legend}</ul></div>')
    rows = []
    for r in state["rows"]:
        d, hit, p = r["defect"], r["detected"] == "yes", PARAMS.get(r["defect"], {})
        crit = f'thr {p.get("thr", "–")}, min {p.get("min_area", "–")} px' if p else "–"
        rows.append(
            f'<div class="sg-crow{" sg-crow--hit" if hit else ""}" role="row">'
            f'<span role="cell" class="sg-c-name">{_swatch(d)}<span class="sg-mono">{d}</span></span>'
            f'<span role="cell" class="sg-c-status">{"Detected" if hit else "Not detected"}</span>'
            f'<span role="cell" data-l="Mask area" class="sg-num">{int(r["area (px)"]):,} px</span>'
            f'<span role="cell" data-l="Share of strip" class="sg-num">{float(r["area (%)"]):.2f} %</span>'
            f'<span role="cell" data-l="Image-level score" class="sg-num">{float(r["presence prob."]):.3f}</span>'
            f'<span role="cell" data-l="Peak pixel score" class="sg-num">{float(r["max pixel prob."]):.3f}</span>'
            f'<span role="cell" data-l="Criteria" class="sg-num">{crit}</span></div>')
    return (f'<div class="sg-classes" role="table" aria-label="Class-level results">{head}{"".join(rows)}</div>'
            '<p class="sg-foot">Scores are raw model outputs averaged over models and views, not calibrated '
            "probabilities. Mask area is zero for classes that did not meet the detection criteria.</p>")


def calibration_html():
    if LOAD_ERROR or not PARAMS:
        return ""
    rows = "".join(
        f'<tr><th scope="row">{_swatch(d, 10)} {d}</th><td>{PARAMS[d]["thr"]}</td><td>{PARAMS[d]["min_area"]}</td>'
        f'<td>{PARAMS[d]["cls_thr"]}</td></tr>' for d in DEFECTS if d in PARAMS)
    src = []
    if INFO.get("oof_images"):
        src.append(f'tuned on {INFO["oof_images"]:,} out-of-fold images')
    if INFO.get("objective"):
        src.append(f'objective “{html.escape(str(INFO["objective"]))}”')
    gates_off = all(float(PARAMS[d]["cls_thr"]) == 0.0 for d in DEFECTS if d in PARAMS)
    gate = ("All presence thresholds (<code>cls_thr</code>) are 0.0, so the presence gate is inactive and detection "
            "is decided by the pixel threshold and minimum area alone." if gates_off else
            "A class is also required to reach its image-level score threshold <code>cls_thr</code>.")
    note = (f'Active post-processing for the {"ensemble" if len(MODELS) > 1 else "single model"}'
            f'{" (" + ", ".join(src) + ")" if src else ""}. Pixels above <code>thr</code> form the mask; a class is '
            f"reported when its total mask area reaches <code>min_area</code> px. {gate}")
    if ENSEMBLE_SELECTABLE:
        note += " Single-model runs use the separate single-model calibration file."
    return (f'<div class="sg-calib"><p>{note}</p><div class="sg-scroll"><table class="sg-tbl"><thead><tr>'
            '<th scope="col">Class</th><th scope="col">thr</th><th scope="col">min_area</th><th scope="col">cls_thr</th>'
            f"</tr></thead><tbody>{rows}</tbody></table></div></div>")


UPSCALE = getattr(MODELS[0], "up", 2) if MODELS else 2

VALIDATION = f"""
<section class="sg-validation" aria-labelledby="sg-val-title">
  <h2 id="sg-val-title" class="sg-h2">Model &amp; validation</h2>
  <div class="sg-vgrid">
    <article>
      <h3>Model</h3>
      <ul>
        <li>U-Net with an ImageNet-pretrained ResNet34 encoder, scSE decoder attention and an auxiliary image-level
            presence head per class; input upscaled {UPSCALE}× inside the network.</li>
        <li>Trained on two cross-validation folds with BCE, Dice, Lovász and presence losses, inverse-frequency
            sampling and EMA weights.</li>
        <li>Inference averages sigmoid scores over the selected fold models and up to four flip views; per-class
            thresholds were tuned on out-of-fold predictions made with the same four views.</li>
      </ul>
      <h3>This server</h3>
      <p>{len(MODELS)} checkpoint(s) loaded, running on {"GPU" if DEVICE == "cuda" else "CPU"}. The hosted Hugging Face
         Space runs on shared ZeroGPU hardware; local runs use the CPU. Their timings are not comparable.</p>
    </article>
    <article>
      <h3>Evidence <span class="sg-pill">research results</span></h3>
      <p>Independent holdout of 1,140 images, final training run of 2026-12-10 (fold-0 models, post-processing tuned on a
         separate 1,139-image calibration half).</p>
      <div class="sg-scroll"><table class="sg-tbl sg-tbl--num">
        <thead><tr><th scope="col">Model</th><th scope="col">Epochs</th><th scope="col">Proxy score</th>
          <th scope="col">Fg Dice</th><th scope="col">Pixel F1</th></tr></thead>
        <tbody>
          <tr class="sg-strong"><th scope="row">U-Net ResNet34 scSE</th><td>22</td><td>0.7430</td><td>0.6404</td><td>0.6439</td></tr>
          <tr><th scope="row">FPN ResNet18</th><td>10</td><td>0.6936</td><td>0.5715</td><td>0.5801</td></tr>
          <tr><th scope="row">U-Net from scratch</th><td>10</td><td>0.5472</td><td>0.3828</td><td>0.2536</td></tr>
        </tbody></table></div>
      <dl class="sg-scores">
        <dt class="sg-num">0.7430</dt><dd>Single fold-0 model on the independent local holdout (proxy score).</dd>
        <dt class="sg-num">0.7431</dt><dd>Two-fold ensemble on pooled out-of-fold data with thresholds tuned on the same
          4,558 images. Optimistic; not independent test performance.</dd>
        <dt class="sg-num">0.69551</dt><dd>Kaggle Version 14 submission, scored externally and completed after the
          original competition deadline (author-reported). The notebook version behind it is not identified, so it is
          not attributed to the deployed ensemble.</dd>
        <dt>n/a</dt><dd>An independent evaluation score for the deployed two-fold ensemble has not been established.</dd>
      </dl>
      <p class="sg-fine">Proxy score = 0.70 × foreground Dice + 0.20 × false-positive area score + 0.10 × empty-mask accuracy.
         The official false-positive formula was not published. An earlier comparison run of 2026-11-30 (8, 5 and 3 epochs)
         scored 0.6504, 0.4666 and 0.6406 for the same three architectures.</p>
    </article>
    <article>
      <h3>Known failure cases</h3>
      <ul>
        <li>Rare classes are the weakest. Out-of-fold, the predicted region had zero overlap with the annotation for
            30.9 % of <span class="sg-mono">defect_a</span> and 34.9 % of <span class="sg-mono">defect_b</span> examples
            (8.0 % and 8.2 % for <span class="sg-mono">defect_c</span> and <span class="sg-mono">defect_d</span>).</li>
        <li><span class="sg-mono">defect_c</span> produces the most false positives (empty-mask accuracy 0.883 out-of-fold).</li>
        <li>Other image sizes are resized to 800 × 128, which can distort geometry and shift intensity statistics.</li>
        <li>Detection uses the total mask area per class; there is no connected-component filtering, so scattered
            fragments can add up.</li>
        <li>Scores are raw model outputs, not calibrated probabilities. <span class="sg-mono">defect_a</span> to
            <span class="sg-mono">defect_d</span> are the dataset's anonymised labels.</li>
        <li>Trained on one dataset of grayscale strips; not validated on a production line.</li>
      </ul>
      <h3>Provenance</h3>
      <ul class="sg-links">
        <li><a href="{REPO}/tree/main/experiments/2026-12-10_final_two_fold_run" target="_blank" rel="noopener">Final run records (2026-12-10)</a></li>
        <li><a href="{REPO}/tree/main/experiments/2026-11-30_three_model_comparison" target="_blank" rel="noopener">Earlier comparison (2026-11-30)</a></li>
        <li><a href="{REPO}/blob/main/docs/analysis/model_limitations_and_failure_cases.md" target="_blank" rel="noopener">Failure-case analysis</a></li>
        <li><a href="{REPO}/tree/main/docs/architecture" target="_blank" rel="noopener">Architecture notes</a></li>
        <li><a href="{REPO}/blob/main/docs/reproducibility/reproducibility_checklist.md" target="_blank" rel="noopener">Reproducibility checklist</a></li>
      </ul>
    </article>
  </div>
</section>
"""

FOOTER = f"""
<footer class="sg-footer">
  <span>Project by Yash Raj (23f2004827), IIT Madras BS, DL &amp; GenAI Project. Later product work builds on that research.</span>
  <a href="{REPO}" target="_blank" rel="noopener">Source, notebooks and experiment logs</a>
</footer>
"""


# ----------------------------------------------------------------------------- event handlers
def on_input_change(image):
    """New or cleared input: drop every result derived from the previous image."""
    gray = prepare(image)[0] if image is not None else None
    kind = "unavailable" if LOAD_ERROR else ("idle" if image is None else "ready")
    return (None, None, "", None, None,                                  # state + hidden API outputs
            input_info_html(image), outcome_html(kind), viewer_html(gray), class_rows_html(None),
            gr.update(interactive=image is not None and not LOAD_ERROR),
            gr.update(value=None, interactive=False))


def on_run_start(use_tta, use_both_folds):
    return (outcome_html("running", running=_passes(use_tta, use_both_folds)),
            gr.update(interactive=False, value="Inspecting…"), gr.update(interactive=False))


def on_run_end(image):
    return gr.update(interactive=image is not None and not LOAD_ERROR, value="Run inspection"), gr.update(interactive=True)


def _write_export(state, image_info):
    payload = {
        "application": "SurfaceGuard AI (research prototype; not validated on a production line)",
        "input": image_info,
        "analysis_grid": {"width": W0, "height": H0},
        "run": state["run"],
        "detected_classes": state["detected"],
        "union_area_px": state["union_px"],
        "classes": state["rows"],
        "mask_rle": state["rle"],
        "rle_format": "1-indexed start/length pairs, column-major over the 128 x 800 mask",
        "post_processing": {d: PARAMS[d] for d in DEFECTS if d in PARAMS},
        "note": "Scores are raw model outputs, not calibrated probabilities.",
    }
    fd, path = tempfile.mkstemp(prefix="surfaceguard_result_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(payload, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def on_run_success(image, summary, table, rle, view, opacity, contours, labels, layout):
    gray, _ = prepare(image)
    masks = {d: rle_decode(rle.get(d, "")) for d in DEFECTS if rle.get(d)}
    rows = [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in table.to_dict("records")]
    state = {"masks": masks, "rows": rows, "rle": dict(rle), "run": parse_summary(summary),
             "detected": [r["defect"] for r in rows if r["detected"] == "yes"], "union_px": union_area(masks)}
    path = _write_export(state, describe_input(image))
    return (state, outcome_html("result", state), viewer_html(gray, state, view, opacity, contours, labels, layout),
            class_rows_html(state), gr.update(value=path, interactive=True))


def on_run_failure():
    return outcome_html("error")


def on_display_change(image, state, view, opacity, contours, labels, layout):
    """Re-render stored results only. Never calls the model."""
    gray = prepare(image)[0] if image is not None else None
    return viewer_html(gray, state, view, opacity, contours, labels, layout)


# ----------------------------------------------------------------------------- theme and styles
THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_sm,
    spacing_size=gr.themes.sizes.spacing_md,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "Menlo", "monospace"],
).set(
    body_background_fill="#F2F3EF", body_background_fill_dark="#11171B",
    body_text_color="#192328", body_text_color_dark="#EDF1F2",
    body_text_color_subdued="#536169", body_text_color_subdued_dark="#A8B6BE",
    background_fill_primary="#FFFFFF", background_fill_primary_dark="#182126",
    background_fill_secondary="#E8ECE8", background_fill_secondary_dark="#202B31",
    block_background_fill="#FFFFFF", block_background_fill_dark="#182126",
    block_border_color="#CCD3D4", block_border_color_dark="#344249",
    block_border_width="1px", block_shadow="none", block_shadow_dark="none",
    block_label_background_fill="#FFFFFF", block_label_background_fill_dark="#182126",
    block_label_text_color="#536169", block_label_text_color_dark="#A8B6BE",
    block_title_text_color="#192328", block_title_text_color_dark="#EDF1F2",
    block_title_text_weight="600", block_label_text_weight="500",
    border_color_primary="#CCD3D4", border_color_primary_dark="#344249",
    border_color_accent="#192328", border_color_accent_dark="#EDF1F2",
    color_accent="#192328", color_accent_soft="#E8ECE8", color_accent_soft_dark="#202B31",
    button_primary_background_fill="#192328", button_primary_background_fill_dark="#EDF1F2",
    button_primary_background_fill_hover="#2C3940", button_primary_background_fill_hover_dark="#FFFFFF",
    button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#11171B",
    button_primary_border_color="#192328", button_primary_border_color_dark="#EDF1F2",
    button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_dark="#202B31",
    button_secondary_text_color="#192328", button_secondary_text_color_dark="#EDF1F2",
    button_secondary_border_color="#CCD3D4", button_secondary_border_color_dark="#344249",
    input_background_fill="#FFFFFF", input_background_fill_dark="#11171B",
    input_border_color="#CCD3D4", input_border_color_dark="#344249",
    checkbox_background_color_selected="#192328", checkbox_background_color_selected_dark="#5E7C8A",
    checkbox_border_color_selected="#192328", checkbox_border_color_selected_dark="#5E7C8A",
    checkbox_label_background_fill="#FFFFFF", checkbox_label_background_fill_dark="#182126",
    checkbox_label_background_fill_selected="#E8ECE8", checkbox_label_background_fill_selected_dark="#202B31",
    checkbox_label_text_color_selected="#192328", checkbox_label_text_color_selected_dark="#EDF1F2",
    slider_color="#192328", slider_color_dark="#EDF1F2",
    table_even_background_fill="#FFFFFF", table_even_background_fill_dark="#182126",
    table_odd_background_fill="#F6F7F4", table_odd_background_fill_dark="#1C262B",
    table_border_color="#DDE2E2", table_border_color_dark="#2C383E",
    loader_color="#536169", loader_color_dark="#A8B6BE",
    link_text_color="#192328", link_text_color_dark="#EDF1F2",
    shadow_drop="none", shadow_drop_lg="none", shadow_spread="0px",
)

CSS = """
:root { --sg-bg:#F2F3EF; --sg-panel:#FFFFFF; --sg-raised:#E8ECE8; --sg-canvas:#11171B; --sg-line:#CCD3D4;
        --sg-ink:#192328; --sg-muted:#536169; --sg-brass:#D5AD70; --sg-brass-ink:#7A5A22; --sg-ok:#2F6B4D;
        --sg-err:#A23B35; --sg-warn-bg:#F6EEDF; --sg-err-bg:#F7E4E2; --sg-focus:#192328; }
.dark { --sg-bg:#11171B; --sg-panel:#182126; --sg-raised:#202B31; --sg-canvas:#090E11; --sg-line:#344249;
        --sg-ink:#EDF1F2; --sg-muted:#A8B6BE; --sg-brass-ink:#D5AD70; --sg-ok:#83B49A; --sg-err:#F08A85;
        --sg-warn-bg:#2A2519; --sg-err-bg:#33201F; --sg-focus:#D5AD70; }
.gradio-container { max-width:min(1280px, 100%) !important; min-width:0 !important; margin:0 auto !important;
                    padding:0 24px !important; box-sizing:border-box; }
/* let layout wrappers and custom blocks shrink to the viewport (grid/flex items default to min-width:auto) */
.gradio-container main, .gradio-container .contain, .gradio-container .column, .gradio-container .row > *,
.gradio-container .html-container, .gradio-container .prose, .sg-html, .sg-viewer, .sg-viewer > *, .sg-vgrid > *,
.sg-outcome > *, .sg-metrics > *, .sg-crow > *, .sg-fig, .sg-canvas { min-width:0; }
.sg-controls .checkbox-container { white-space:nowrap; }
.gradio-container :focus-visible { outline:2px solid var(--sg-focus) !important; outline-offset:2px; }
.sg-num { font-variant-numeric:tabular-nums; }
.sg-mono { font-family:var(--font-mono); font-size:.92em; }
.sg-html { padding:0 !important; border:0 !important; background:transparent !important; }

/* header */
.sg-header { display:grid; grid-template-columns:auto 1fr auto; align-items:center; gap:16px;
             padding:16px 0; border-bottom:1px solid var(--sg-line); }
.sg-brand { display:flex; align-items:center; gap:12px; color:var(--sg-ink); }
.sg-mark { flex:none; }
.sg-word { margin:0 !important; font-size:20px !important; font-weight:600 !important; line-height:1.1 !important; }
.sg-word span { font-weight:400; color:var(--sg-brass-ink); }
.sg-tag { margin:2px 0 0 !important; font-size:12px; letter-spacing:.04em; color:var(--sg-muted); }
.sg-desc { margin:0 !important; font-size:14px; color:var(--sg-muted); }
.sg-status { display:flex; align-items:center; gap:8px; padding:8px 12px; border:1px solid var(--sg-line);
             background:var(--sg-panel); font-size:13px; line-height:1.3; }
.sg-status b { display:block; font-weight:600; } .sg-status small { color:var(--sg-muted); font-size:12px; }
.sg-dot { width:8px; height:8px; border-radius:50%; flex:none; }
.sg-status--ok b { color:var(--sg-ok); } .sg-status--ok .sg-dot { background:var(--sg-ok); }
.sg-status--err b { color:var(--sg-err); } .sg-status--err .sg-dot { background:var(--sg-err); }
.sg-notice { margin-top:12px; padding:12px 16px; border:1px solid var(--sg-err); background:var(--sg-err-bg);
             font-size:14px; overflow-wrap:anywhere; }

/* input column */
.sg-h2 { font-size:13px !important; font-weight:600 !important; letter-spacing:.06em; text-transform:uppercase;
         color:var(--sg-muted) !important; margin:24px 0 8px !important; }
.sg-info { font-size:13px; color:var(--sg-muted); padding:8px 12px; border-left:3px solid var(--sg-line);
           background:var(--sg-panel); }
.sg-info p { margin:0 !important; } .sg-info ul { margin:4px 0 0 !important; padding-left:18px !important; }
.sg-info--warn { border-left-color:var(--sg-brass); background:var(--sg-warn-bg); color:var(--sg-ink); }
.sg-info--err { border-left-color:var(--sg-err); color:var(--sg-err); }
.sg-input-img { min-height:0 !important; }
button.sg-run { min-height:48px; font-size:16px !important; font-weight:600 !important; }
.gradio-container button.sg-run:focus-visible, .gradio-container button:focus-visible { outline:3px solid var(--sg-focus) !important;
  outline-offset:3px !important; box-shadow:none !important; }

/* outcome */
.sg-outcome { display:grid; grid-template-columns:minmax(0,1.6fr) minmax(0,1fr); gap:24px; padding:16px 24px;
              background:var(--sg-panel); border:1px solid var(--sg-line); border-top:4px solid var(--sg-line); height:100%; box-sizing:border-box; }
.sg-outcome--hit { border-top-color:var(--sg-brass); }
.sg-outcome--clear { border-top-color:#6F7F87; }
.sg-outcome--running { border-top-color:var(--sg-brass); border-top-style:dashed; }
.sg-outcome--error, .sg-outcome--unavailable { border-top-color:var(--sg-err); }
.sg-out-title { margin:0 0 8px !important; font-size:22px !important; font-weight:600 !important; line-height:1.25 !important; color:var(--sg-ink); }
.sg-out-title--clear { font-size:18px !important; }
.sg-outcome--error .sg-out-title, .sg-outcome--unavailable .sg-out-title { color:var(--sg-err); }
.sg-outcome p, .sg-outcome li { font-size:14px; line-height:1.5; }
.sg-steps { margin:0 !important; padding-left:20px !important; }
.sg-proto { margin:12px 0 0 !important; font-size:13px !important; color:var(--sg-muted); padding-top:8px;
            border-top:1px solid var(--sg-line); }
.sg-resize { font-size:13px !important; color:var(--sg-brass-ink); margin:8px 0 0 !important; }
.sg-metrics { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:16px; margin-top:12px; }
.sg-metric { display:flex; flex-direction:column; gap:2px; }
.sg-metric-label { font-size:12px; color:var(--sg-muted); }
.sg-metric-value { font-size:20px; font-weight:600; color:var(--sg-ink); }
.sg-metric-sub { font-size:12px; color:var(--sg-muted); }
.sg-chips { list-style:none; display:flex; flex-wrap:wrap; gap:8px 16px; margin:0 !important; padding:0 !important; }
.sg-chips li { display:flex; align-items:center; gap:8px; margin:0 !important; font-size:14px; }
.sg-sw { flex:none; vertical-align:middle; }
.sg-guide { font-size:13px; border-left:1px solid var(--sg-line); padding-left:24px; }
.sg-guide summary { font-weight:600; font-size:14px; cursor:pointer; color:var(--sg-ink); }
.sg-guide p { font-size:13px !important; color:var(--sg-muted); margin:8px 0 !important; }
.sg-guide-list { list-style:none; margin:0 !important; padding:0 !important; }
.sg-guide-list li { display:grid; grid-template-columns:14px 1fr auto; gap:8px; align-items:center; margin:0 !important;
                    padding:4px 0; border-bottom:1px solid var(--sg-line); font-size:13px !important; }
.sg-guide-list li.sg-hl { font-weight:600; }

/* viewer */
.sg-viewer { display:grid; gap:16px; }
.sg-layout-side { grid-template-columns:repeat(2,minmax(0,1fr)); }
.sg-fig { margin:0 !important; }
.sg-fig figcaption { font-size:13px; font-weight:600; margin-bottom:4px; color:var(--sg-ink); }
.sg-fig figcaption span { font-weight:400; color:var(--sg-muted); margin-left:8px; }
.sg-layout-stacked .sg-fig + .sg-fig .sg-ruler { display:none; }
.sg-ruler { position:relative; height:28px; color:var(--sg-muted); }
.sg-ruler svg { position:absolute; left:0; right:0; bottom:0; width:100%; height:12px; display:block; }
.sg-ruler-labels span { position:absolute; top:0; transform:translateX(-50%); font-size:11px; line-height:14px; }
.sg-ruler-labels span:first-child { transform:none; } .sg-ruler-labels span.sg-r-end { transform:translateX(-100%); }
.sg-canvas { position:relative; background:var(--sg-canvas); line-height:0; }
.sg-canvas img { display:block; width:100%; height:auto; aspect-ratio:800 / 128; }
.sg-canvas--pending { aspect-ratio:800 / 128; display:flex; align-items:center; justify-content:center;
                      line-height:1.4; border:1px dashed var(--sg-line); }
.sg-canvas--pending p { color:#A8B6BE; font-size:13px; margin:0 !important; padding:0 12px; text-align:center; }
.sg-label--in { transform:translate(4px,4px) !important; }
.sg-label { position:absolute; transform:translate(0,-110%); font:600 11px/1 var(--font-mono); color:#EDF1F2;
            background:rgba(9,14,17,.86); border-left:3px solid; padding:3px 5px; white-space:nowrap; pointer-events:none; }
.sg-empty-canvas { background:var(--sg-canvas); aspect-ratio:800 / 150; display:flex; align-items:center;
                   justify-content:center; padding:16px; }
.sg-empty-canvas p { color:#A8B6BE; font-size:14px; max-width:44ch; text-align:center; margin:0 !important; line-height:1.5; }
.sg-controls { gap:12px !important; align-items:stretch; margin-top:12px; }

/* class rows */
.sg-classes { border:1px solid var(--sg-line); background:var(--sg-panel); }
.sg-crow { display:grid; grid-template-columns:1.3fr 1fr 1fr 1fr 1fr 1fr 1.4fr; gap:12px; padding:10px 16px;
           border-top:1px solid var(--sg-line); align-items:center; font-size:14px; }
.sg-crow--head { border-top:0; font-size:12px; font-weight:600; color:var(--sg-muted); }
.sg-crow--hit { background:var(--sg-raised); box-shadow:inset 4px 0 0 var(--sg-brass); }
.sg-crow--hit .sg-c-status { font-weight:600; }
.sg-crow > span:nth-child(n+3) { text-align:right; }
.sg-crow--head > span:nth-child(n+3) { text-align:right; }
.sg-c-name { display:flex; align-items:center; gap:8px; }
.sg-classes--empty { padding:12px 16px; } .sg-classes--empty p { margin:0 0 8px !important; font-size:14px; color:var(--sg-muted); }
.sg-foot { font-size:12px !important; color:var(--sg-muted); margin:8px 0 0 !important; }

/* tables and validation */
.sg-scroll { overflow-x:auto; max-width:100%; }
.sg-tbl { border-collapse:collapse !important; width:100%; font-size:13px; border:0 !important; }
.sg-tbl th, .sg-tbl td { padding:6px 12px 6px 0 !important; border:0 !important; border-bottom:1px solid var(--sg-line) !important;
                         background:transparent !important; text-align:left; white-space:nowrap; }
.sg-tbl tr, .sg-tbl thead, .sg-tbl tbody { border:0 !important; background:transparent !important; }
.sg-tbl td { font-variant-numeric:tabular-nums; text-align:right; } .sg-tbl thead th:not(:first-child) { text-align:right; }
.sg-tbl thead th { font-size:12px; color:var(--sg-muted); font-weight:600; }
.sg-tbl tbody th { font-weight:500; }
.sg-strong th, .sg-strong td { font-weight:600 !important; }
.sg-calib p { font-size:13px; color:var(--sg-muted); margin:0 0 8px !important; line-height:1.5; }
.sg-validation { border-top:1px solid var(--sg-line); margin-top:32px; }
.sg-vgrid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.3fr) minmax(0,1fr); gap:32px; }
.sg-tbl thead th { white-space:normal !important; vertical-align:bottom; }
.sg-vgrid h3 { font-size:15px !important; font-weight:600 !important; margin:0 0 8px !important; color:var(--sg-ink); }
.sg-vgrid h3 + * { margin-top:0 !important; } .sg-vgrid ul + h3, .sg-vgrid p + h3 { margin-top:16px !important; }
.sg-vgrid ul { margin:0 !important; padding-left:18px !important; }
.sg-vgrid li, .sg-vgrid p { font-size:14px; line-height:1.55; color:var(--sg-ink); }
.sg-vgrid li { margin-bottom:6px; }
.sg-pill { font-size:11px; font-weight:600; letter-spacing:.04em; color:var(--sg-brass-ink); border:1px solid currentColor;
           padding:1px 6px; margin-left:8px; vertical-align:2px; }
.sg-scores { margin:12px 0 0 !important; display:grid; grid-template-columns:auto 1fr; gap:6px 12px; font-size:13px; }
.sg-scores dt { font-weight:600; } .sg-scores dd { margin:0 !important; color:var(--sg-muted); line-height:1.45; }
.sg-fine { font-size:12px !important; color:var(--sg-muted) !important; margin-top:12px !important; line-height:1.5 !important; }
.sg-links { list-style:none; padding-left:0 !important; } .sg-links a { color:var(--sg-ink); }
.sg-footer { display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px 24px; font-size:13px; color:var(--sg-muted);
             border-top:1px solid var(--sg-line); padding:16px 0 8px; margin-top:32px; }
.sg-footer a { color:var(--sg-ink); }

@media (max-width: 1100px) {
  .sg-layout-side { grid-template-columns:1fr; }
  .sg-layout-side .sg-fig + .sg-fig .sg-ruler { display:none; }
  .sg-outcome { grid-template-columns:1fr; }
  .sg-guide { border-left:0; padding-left:0; border-top:1px solid var(--sg-line); padding-top:12px; }
  .sg-vgrid { grid-template-columns:1fr 1fr; }
}
@media (max-width: 900px) {
  .sg-header { grid-template-columns:1fr auto; } .sg-desc { display:none; }
  .sg-metrics { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .sg-crow--head { display:none; }
  .sg-crow { grid-template-columns:1fr 1fr; gap:4px 16px; padding:12px 16px; }
  .sg-crow > span:nth-child(n+3) { text-align:left; display:flex; justify-content:space-between; gap:8px; font-size:13px; }
  .sg-crow > span[data-l]::before { content:attr(data-l); color:var(--sg-muted); }
  .sg-c-status { text-align:right; }
  .sg-vgrid { grid-template-columns:1fr; gap:24px; }
  .sg-guide-list { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); column-gap:16px; }
}
@media (max-width: 520px) {
  .sg-guide-list { display:block; }
  .gradio-container { padding:0 12px !important; }
  .sg-header { grid-template-columns:1fr; gap:8px; } .sg-status { justify-self:start; }
  .sg-outcome { padding:16px; }
  .sg-out-title { font-size:19px !important; }
  .sg-crow { grid-template-columns:1fr; }
  .sg-c-status { text-align:left; }
  .sg-ruler-labels span:nth-child(even) { display:none; }
}
"""

# ----------------------------------------------------------------------------- layout
EXAMPLES_DIR = ROOT / "examples"
EXAMPLES = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")) \
    if EXAMPLES_DIR.exists() else []

with gr.Blocks(title="SurfaceGuard AI") as demo:
    session = gr.State(None)
    gr.HTML(HEADER + LOAD_NOTICE, elem_classes="sg-html", padding=False)

    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            gr.HTML('<h2 class="sg-h2">Input strip</h2>', elem_classes="sg-html", padding=False)
            inp = gr.Image(label="Surface strip", type="numpy",
                           sources=["upload", "clipboard"], height=150, elem_classes="sg-input-img")
            input_info = gr.HTML(input_info_html(None), elem_classes="sg-html", padding=False)
            btn = gr.Button("Run inspection", variant="primary", size="lg", elem_classes="sg-run", interactive=False)
            if EXAMPLES:
                gr.Examples([[str(p)] for p in EXAMPLES], inputs=[inp],
                            label="Illustrative examples: synthetic strips generated by "
                                  "scripts/make_illustrative_examples.py (not real surface data)")
        with gr.Column(scale=8, min_width=280):
            gr.HTML('<h2 class="sg-h2">Inspection outcome</h2>', elem_classes="sg-html", padding=False)
            outcome = gr.HTML(outcome_html("unavailable" if LOAD_ERROR else "idle"), elem_classes="sg-html",
                              padding=False)

    gr.HTML('<h2 class="sg-h2">Inspection view</h2>', elem_classes="sg-html", padding=False)
    viewer = gr.HTML(viewer_html(None), elem_classes="sg-html", padding=False)
    with gr.Row(elem_classes="sg-controls"):
        with gr.Column(min_width=300, scale=3):
            view = gr.Radio(VIEWS, value="Overlay", label="Prediction view")
        with gr.Column(min_width=220, scale=2):
            opacity = gr.Slider(0, 100, value=35, step=5, label="Mask fill opacity (%)")
        with gr.Column(min_width=160, scale=1):
            contours = gr.Checkbox(value=True, label="Contours")
            labels = gr.Checkbox(value=True, label="Class labels")
        with gr.Column(min_width=260, scale=2):
            layout = gr.Radio(["Stacked", "Side by side"], value="Stacked", label="Layout (side by side on wide screens)")

    gr.HTML('<h2 class="sg-h2">Class-level results</h2>', elem_classes="sg-html", padding=False)
    classes = gr.HTML(class_rows_html(None), elem_classes="sg-html", padding=False)

    with gr.Accordion("Advanced inference settings", open=False):
        tta = gr.Checkbox(value=True, label="Test-time augmentation (4 flip views; calibrated default)")
        both = gr.Checkbox(value=len(MODELS) > 1, interactive=ENSEMBLE_SELECTABLE,
                           label="Use both fold models (ensemble)")
        gr.HTML(calibration_html(), elem_classes="sg-html", padding=False)

    with gr.Accordion("Export and RLE output", open=False):
        download = gr.DownloadButton("Download result (JSON)", value=None, interactive=False, variant="secondary")
        gr.HTML('<p class="sg-foot">The JSON file contains the per-class measurements, the run configuration and the '
                "exact masks as RLE. RLE format: 1-indexed start and length pairs, column-major over the 128 × 800 "
                "mask; an empty string means no mask.</p>", elem_classes="sg-html", padding=False)
        out_rle = gr.JSON(label="mask_rle for all four defect classes (competition format)")

    # Outputs of the public /segment endpoint. They stay registered with the same types; the
    # workstation renders its own views from them.
    out_img = gr.Image(label="Predicted defect masks", visible=False)
    out_md = gr.Markdown(visible=False)
    out_tab = gr.Dataframe(label="Per-class result", interactive=False, visible=False,
                           headers=["defect", "detected", "area (px)", "area (%)", "presence prob.", "max pixel prob."])

    gr.HTML(VALIDATION + FOOTER, elem_classes="sg-html", padding=False)

    display = [view, opacity, contours, labels, layout]
    private = dict(queue=False, api_visibility="private")

    inp.change(on_input_change, inputs=[inp],
               outputs=[session, out_img, out_md, out_tab, out_rle, input_info, outcome, viewer, classes, btn, download],
               **private)
    btn.click(on_run_start, inputs=[tta, both], outputs=[outcome, btn, inp], **private)
    run = btn.click(segment, inputs=[inp, tta, both], outputs=[out_img, out_md, out_tab, out_rle],
                    api_name="segment", show_progress="hidden")
    run.success(on_run_success, inputs=[inp, out_md, out_tab, out_rle] + display,
                outputs=[session, outcome, viewer, classes, download], **private)
    run.failure(on_run_failure, outputs=[outcome], **private)
    run.then(on_run_end, inputs=[inp], outputs=[btn, inp], **private)
    for control in (view, contours, labels, layout):
        control.change(on_display_change, inputs=[inp, session] + display, outputs=[viewer], show_progress="hidden",
                       **private)
    opacity.change(on_display_change, inputs=[inp, session] + display, outputs=[viewer], show_progress="hidden",
                   trigger_mode="always_last", **private)

if __name__ == "__main__":
    demo.queue(max_size=16).launch(theme=THEME, css=CSS, head=FAVICON,
                                                                       footer_links=["api", "settings"])
