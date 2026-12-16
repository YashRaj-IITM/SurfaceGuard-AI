"""Tests for the workstation layer of deployment/app.py (no gradio, GPU or trained weights needed).

They check that the views are derived exactly from segment's outputs: masks decoded from its RLE,
area measurements, the rendering modes, input warnings, honest wording, and that display changes
never run the model again.
"""
import json
import re

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("cv2")

from test_deployment_app import DEFECTS, ckpt, load_app, params  # noqa: F401,E402  (fixture re-export)


@pytest.fixture
def app(load_app):  # noqa: F811
    return load_app([("m0.pt", ckpt), ("params.json", params(["m0"], thr=0.05))])


def _run(app, img, tta=False):
    _, summary, table, rle = app.segment(img, tta, False)
    return summary, table, rle


def test_rle_decode_is_exact_inverse(app):
    rng = np.random.default_rng(3)
    for p in (0.0, 0.02, 0.5, 1.0):
        m = rng.random((128, 800)) < p
        assert np.array_equal(app.rle_decode(app.rle_encode(m)), m)
    assert not app.rle_decode("").any()


def test_success_state_matches_segment_outputs(app):
    img = (np.random.default_rng(0).random((128, 800)) * 255).astype(np.uint8)
    summary, table, rle = _run(app, img)
    state, outcome, viewer, classes, download = app.on_run_success(
        img, summary, table, rle, "Overlay", 35, True, True, "Stacked")
    hits = list(table.defect[table.detected == "yes"])
    assert hits and state["detected"] == hits
    for _, row in table.iterrows():                       # decoded masks reproduce the table's areas
        m = state["masks"].get(row["defect"])
        assert (0 if m is None else int(m.sum())) == row["area (px)"]
    union = np.logical_or.reduce([state["masks"][d] for d in hits]).sum()
    assert state["union_px"] == union <= sum(int(state["masks"][d].sum()) for d in hits)
    assert f"{100 * union / (128 * 800):.2f} %" in outcome and f"{union:,} of 102,400 px" in outcome
    assert "union of classes" in outcome if len(hits) > 1 else True
    assert state["run"]["passes"] == 1 and state["run"]["seconds"] is not None
    assert "Research prototype. Not validated on a production line." in outcome


def test_no_detection_wording(app):
    img = np.zeros((128, 800), np.uint8)
    summary, table, rle = _run(app, img)
    table["detected"] = "no"
    rle = {d: "" for d in DEFECTS}
    _, outcome, *_ = app.on_run_success(img, summary, table, rle, "Overlay", 35, True, True, "Stacked")
    assert "No defect regions met the configured detection criteria." in outcome
    assert "0.00 %" in outcome


def test_render_strip_consistency(app):
    gray = (np.arange(128 * 800) % 251).astype(np.uint8).reshape(128, 800)
    mask = np.zeros((128, 800), bool)
    mask[40:80, 100:300] = True
    masks = {"defect_c": mask}
    orig = app.render_strip(gray, masks, "Original", 35, True)
    big = np.repeat(np.repeat(gray, 2, 0), 2, 1)
    assert np.array_equal(orig[..., 0], big)                       # original view = model input pixels
    over = app.render_strip(gray, masks, "Overlay", 40, False)
    m2 = np.repeat(np.repeat(mask, 2, 0), 2, 1)
    assert np.array_equal(over[~m2][:, 0], big[~m2])               # untouched outside the mask
    exp = (0.6 * big[m2].astype(np.float32) + 0.4 * app.COLORS["defect_c"][0]).astype(np.uint8)
    assert np.array_equal(over[m2][:, 0], exp)                     # exact alpha blend inside
    zero = app.render_strip(gray, masks, "Overlay", 0, False)
    assert np.array_equal(zero[..., 0], big)                       # 0 % opacity = original
    only = app.render_strip(gray, masks, "Mask only", 35, False)
    assert (only[~m2] == np.array(app.CANVAS, np.uint8)).all()     # nothing drawn outside masks
    assert (only[m2] != np.array(app.CANVAS, np.uint8)).any(axis=-1).all()


def test_display_change_never_runs_the_model(app, monkeypatch):
    img = (np.random.default_rng(0).random((128, 800)) * 255).astype(np.uint8)
    summary, table, rle = _run(app, img)
    state = app.on_run_success(img, summary, table, rle, "Overlay", 35, True, True, "Stacked")[0]

    def boom(*a, **k):
        raise AssertionError("model called during a display change")
    monkeypatch.setattr(app, "predict_probs", boom)
    monkeypatch.setattr(app, "segment", boom)
    for view in app.VIEWS:
        for layout in ("Stacked", "Side by side"):
            html = app.on_display_change(img, state, view, 70, False, False, layout)
            assert "data:image/png;base64," in html


def test_input_change_clears_results(app):
    out = app.on_input_change(None)
    assert out[0] is None and out[1] is None and out[3] is None and out[4] is None
    assert "No inspection yet" in out[6]
    out = app.on_input_change(np.zeros((128, 800), np.uint8))
    assert out[0] is None and "Ready to inspect" in out[6] and "Matches the 800 × 128" in out[5]


def test_input_warnings(app):
    assert "aspect ratio changes" in app.input_info_html(np.zeros((300, 400), np.uint8))
    assert "same 6.25 : 1" in app.input_info_html(np.zeros((256, 1600), np.uint8))
    rgb = np.zeros((128, 800, 3), np.uint8)
    rgb[..., 0] = 50
    assert "converted to grayscale" in app.input_info_html(rgb)
    gray_rgb = np.zeros((128, 800, 3), np.uint8)
    assert "converted to grayscale" not in app.input_info_html(gray_rgb)


def test_export_file_roundtrip(app):
    img = (np.random.default_rng(0).random((128, 800)) * 255).astype(np.uint8)
    summary, table, rle = _run(app, img)
    state, *_ = app.on_run_success(img, summary, table, rle, "Overlay", 35, True, True, "Stacked")
    path = app._write_export(state, app.describe_input(img))
    data = json.load(open(path))
    assert data["mask_rle"] == rle and data["union_area_px"] == state["union_px"]
    for d, s in rle.items():
        assert int(app.rle_decode(s).sum()) == int(table.set_index("defect").loc[d, "area (px)"])


def test_validation_text_keeps_score_distinctions(app):
    v = app.VALIDATION
    assert "0.7430" in v and "Single fold-0 model" in v
    assert "0.7431" in v and "not independent" in v
    flat = " ".join(v.split())
    assert "0.69551" in flat and "not attributed to the deployed ensemble" in flat
    assert "has not been established" in v
    assert re.search(r"2026-12-10", v) and re.search(r"2026-11-30", v)


def test_presence_gate_wording_follows_config(app):
    assert "presence gate is inactive" in app.calibration_html()   # fixture uses cls_thr = 0.0
