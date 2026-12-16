"""Smoke tests for the Hugging Face app (deployment/app.py) without gradio, a GPU or trained weights.

``gradio`` and ``spaces`` are replaced by stubs, ``app.py`` is copied into a temporary folder (it looks
for checkpoints next to itself) and imported from there. The checkpoint is an FPN-ResNet18 with random
weights, which the app loads the same way as the deployed U-Net, so these tests check loading, error
handling, pre-processing and output formats, not prediction quality.
"""
import importlib.util
import json
import shutil
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
pytest.importorskip("cv2")

from surfaceguard.models import build_model, save_checkpoint  # noqa: E402
from surfaceguard.rle import rle_decode, rle_encode  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "deployment" / "app.py"
DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]


class GrError(Exception):
    pass


@pytest.fixture
def load_app(tmp_path, monkeypatch):
    gr = mock.MagicMock(name="gradio")
    gr.Error = GrError
    spaces = types.ModuleType("spaces")
    spaces.GPU = lambda *a, **k: (lambda f: f)
    monkeypatch.setitem(sys.modules, "gradio", gr)
    monkeypatch.setitem(sys.modules, "spaces", spaces)
    monkeypatch.delenv("SPACE_ID", raising=False)

    def _load(files=()):
        root = tmp_path / f"space{len(list(tmp_path.iterdir()))}"
        root.mkdir()
        shutil.copy(APP, root / "app.py")
        for name, writer in files:
            writer(root / name)
        spec = importlib.util.spec_from_file_location(f"sg_app_{root.name}", root / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return _load


def ckpt(path):
    save_checkpoint(path, build_model("FPN", "resnet18", False), "FPN", "resnet18", 1, True, True, 0)


def params(models, thr=0.5, min_area=0, cls_thr=0.0):
    def write(path):
        path.write_text(json.dumps(dict(models=models, params={d: dict(thr=thr, min_area=min_area, cls_thr=cls_thr)
                                                               for d in DEFECTS})))
    return write


def test_missing_model_files_are_reported(load_app):
    app = load_app()
    assert app.MODELS == [] and "params_2model.json" in app.LOAD_ERROR and "params.json" in app.LOAD_ERROR
    with pytest.raises(GrError, match="could not be loaded"):
        app.segment(np.zeros((128, 800), np.uint8), True, False)


def test_params_listing_absent_checkpoint(load_app):
    app = load_app([("params.json", params(["unet_r34_fold1"]))])
    assert "unet_r34_fold1.pt" in app.LOAD_ERROR


def test_segment_outputs_and_rle_consistency(load_app):
    # thr just below the sigmoid of random logits so some pixels are kept and RLE strings are non-trivial
    app = load_app([("m0.pt", ckpt), ("params.json", params(["m0"], thr=0.05))])
    assert app.LOAD_ERROR is None and len(app.MODELS) == 1 and app.DEVICE == "cpu"
    with pytest.raises(GrError, match="Upload an image"):
        app.segment(None, False, False)
    img = (np.random.default_rng(0).random((128, 800)) * 255).astype(np.uint8)
    over, summary, table, rle = app.segment(img, False, False)
    assert over.shape == (128, 800, 3) and over.dtype == np.uint8
    assert list(table.defect) == DEFECTS and set(rle) == set(DEFECTS)
    assert "1 model(s) × 1 view(s)" in summary
    for _, row in table.iterrows():
        mask_rle = rle[row["defect"]]
        assert (mask_rle != "") == (row["detected"] == "yes")
        assert rle_decode(mask_rle, 128, 800).sum() == row["area (px)"]
    assert any(table.detected == "yes")


def test_tta_and_resizing_of_rgb_input(load_app):
    app = load_app([("m0.pt", ckpt), ("params.json", params(["m0"]))])
    rgb = (np.random.default_rng(1).random((256, 1600, 3)) * 255).astype(np.uint8)
    over, summary, table, _ = app.segment(rgb, True, False)
    assert over.shape == (128, 800, 3) and "was resized to 800×128" in summary
    assert "4 view(s) = 4 forward passes" in summary and len(table) == 4


def test_app_rle_matches_package_rle():
    src = APP.read_text()
    start = src.index("def rle_encode(")
    ns = {"np": np}
    exec(src[start: src.index("\n\n\n", start)], ns)  # only the function, no gradio needed
    rng = np.random.default_rng(2)
    for _ in range(10):
        m = rng.random((128, 800)) > 0.98
        assert ns["rle_encode"](m) == rle_encode(m)
