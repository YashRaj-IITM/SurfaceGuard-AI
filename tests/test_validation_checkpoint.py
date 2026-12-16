"""Checkpoint and params.json compatibility checks (small models, random weights, CPU)."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from surfaceguard.models import build_model, save_checkpoint  # noqa: E402
from surfaceguard.validation import main, verify_checkpoint, verify_params  # noqa: E402

DEFECTS = ["defect_a", "defect_b", "defect_c", "defect_d"]


@pytest.fixture
def scratch_ckpt(tmp_path):
    path = tmp_path / "scratch_unet.pt"
    save_checkpoint(path, build_model("ScratchUNet", "custom", False), "ScratchUNet", "custom", 1, True, False, 0)
    return path


def test_valid_checkpoint(scratch_ckpt):
    rep = verify_checkpoint(scratch_ckpt, input_hw=(128, 256))
    assert rep.ok, rep.summary()
    assert rep.stats["arch"] == "ScratchUNet" and rep.stats["parameters_m"] == pytest.approx(0.49, abs=0.01)
    assert rep.stats["deployable_in_app"] is False and rep.warnings


def test_smp_checkpoint_is_deployable(tmp_path):
    path = tmp_path / "fpn.pt"
    save_checkpoint(path, build_model("FPN", "resnet18", False), "FPN", "resnet18", 1, True, True, 0)
    rep = verify_checkpoint(path, forward=False)
    assert rep.ok and rep.stats["deployable_in_app"] is True


def test_detects_wrong_class_count(scratch_ckpt):
    rep = verify_checkpoint(scratch_ckpt, n_classes=5)
    assert not rep.ok and "wrong shape" in " ".join(rep.errors)


def test_detects_missing_keys_and_tensors(scratch_ckpt, tmp_path):
    ck = torch.load(scratch_ckpt, weights_only=True)
    torch.save({k: v for k, v in ck.items() if k != "arch"}, tmp_path / "a.pt")
    assert "missing checkpoint keys" in verify_checkpoint(tmp_path / "a.pt").errors[0]
    ck["state"].pop(next(iter(ck["state"])))
    torch.save(ck, tmp_path / "b.pt")
    assert "missing from state" in verify_checkpoint(tmp_path / "b.pt").errors[0]
    (tmp_path / "c.pt").write_bytes(b"not a checkpoint")
    assert "cannot load" in verify_checkpoint(tmp_path / "c.pt").errors[0]


def test_params_json(scratch_ckpt, tmp_path):
    good = dict(models=["scratch_unet"], objective="per_class",
                params={d: dict(thr=0.5, min_area=100, cls_thr=0.4) for d in DEFECTS})
    (tmp_path / "params.json").write_text(json.dumps(good))
    assert verify_params(tmp_path / "params.json").ok
    bad = dict(good, models=["unet_r34_fold1"], params={**good["params"], "defect_b": dict(thr=1.5)})
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    errors = " ".join(verify_params(tmp_path / "bad.json").errors)
    assert "defect_b: needs keys" in errors and "unet_r34_fold1.pt" in errors
    assert main(["checkpoint", str(scratch_ckpt), str(tmp_path / "params.json"), "--no-forward"]) == 0
    assert main(["checkpoint", str(tmp_path / "bad.json")]) == 1
