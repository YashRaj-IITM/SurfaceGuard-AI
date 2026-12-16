"""Regression tests for two bugs found in the smoke run of 2026-12-10.

1. OneCycleLR raised ZeroDivisionError when a run had only a few optimizer steps.
2. ``--runs scratch_unet`` (comparison models only) crashed in make_submission with
   "no finished main-model run" instead of skipping the submission.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from surfaceguard import train  # noqa: E402
from surfaceguard.train import make_scheduler, ready_main_runs  # noqa: E402


def _opt():
    params = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    return torch.optim.AdamW([{"params": [params[0]]}, {"params": [params[1]]}], lr=1e-3)


@pytest.mark.parametrize("total", list(range(1, 41)) + [100, 570])
def test_scheduler_steps_through_short_runs(total):
    opt = _opt()
    sched = make_scheduler(opt, [3e-4, 9e-4], total, pct_start=0.1)
    for _ in range(total):
        opt.step()
        sched.step()
    assert all(lr > 0 for lr in sched.get_last_lr())


def test_scheduler_keeps_notebook_warmup_for_full_runs():
    total = 570 * 22  # ~9114 / 16 steps per epoch x 22 epochs
    sched = make_scheduler(_opt(), [3e-4, 9e-4], total, pct_start=0.1)
    assert isinstance(sched, torch.optim.lr_scheduler.OneCycleLR)
    assert sched._schedule_phases[0]["end_step"] == pytest.approx(0.1 * total - 1)


def test_scheduler_rejects_zero_steps():
    with pytest.raises(ValueError, match="smaller than one batch"):
        make_scheduler(_opt(), [3e-4, 9e-4], 0)


def test_ready_main_runs_requires_checkpoint_and_oof(tmp_path):
    (tmp_path / "unet_r34_fold0.pt").write_bytes(b"x")
    assert ready_main_runs(tmp_path, ["unet_r34_fold0"]) == []
    (tmp_path / "oof_unet_r34_fold0.npz").write_bytes(b"x")
    assert ready_main_runs(tmp_path, ["unet_r34_fold0", "unet_r34_fold1"]) == ["unet_r34_fold0"]


def test_comparison_only_run_skips_submission(fake_dataset, tmp_path, monkeypatch, capsys):
    """Train only scratch_unet (stubbed out): main() must finish and not write a submission."""
    work = tmp_path / "out"

    def fake_train_job(cfg, info, splits, name, **kw):
        return dict(arch=kw["arch"], pretrained=kw["pretrained"], epochs_run=1, run_id=None, history=[])

    monkeypatch.setattr(train, "train_job", fake_train_job)
    train.main(["--input-root", str(fake_dataset), "--work-dir", str(work), "--runs", "scratch_unet",
                "--epochs", "1", "--num-workers", "0", "--no-wandb"])
    assert "submission skipped" in capsys.readouterr().out
    assert not (work / "submission.csv").exists()
    assert (work / "results.json").exists()
