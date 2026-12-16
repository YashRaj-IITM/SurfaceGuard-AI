"""Submission CSV validation, standalone and inside save_submission."""
import numpy as np
import pandas as pd
import pytest

from surfaceguard.rle import rle_encode
from surfaceguard.validation import main, validate_submission

H, W = 128, 800


@pytest.fixture
def sample(fake_dataset):
    return pd.read_csv(fake_dataset / "sample_submission.csv", keep_default_na=False, dtype=str)


def _filled(sample):
    df = sample.copy()
    m = np.zeros((H, W), np.uint8)
    m[10:20, 100:150] = 1
    df["mask_rle"] = " "
    df.loc[0, "mask_rle"] = rle_encode(m)
    return df


def test_valid_submission_and_stats(sample):
    rep = validate_submission(_filled(sample), sample, H * W)
    assert rep.ok, rep.summary()
    assert rep.stats["nonempty_masks"] == 1 and rep.stats["nonempty_by_class"]["defect_a"] == 1


@pytest.mark.parametrize("mutate,message", [
    (lambda d: d.drop(columns="ID"), "columns"),
    (lambda d: d.iloc[:-1], "rows, sample submission has"),
    (lambda d: d.iloc[::-1].reset_index(drop=True), "differ from the sample"),
    (lambda d: d.assign(mask_rle=[" "] * len(d)), "all masks are empty"),
    (lambda d: d.assign(mask_rle=["5 3 6 2"] + [" "] * (len(d) - 1)), "invalid RLE"),
    (lambda d: d.assign(mask_rle=[f"{H * W} 9"] + [" "] * (len(d) - 1)), "invalid RLE"),
])
def test_rejects_bad_submissions(sample, mutate, message):
    rep = validate_submission(mutate(_filled(sample)), sample, H * W)
    assert not rep.ok and message in " ".join(rep.errors)


def test_csv_round_trip_and_cli(sample, fake_dataset, tmp_path):
    path = tmp_path / "submission.csv"
    _filled(sample).to_csv(path, index=False)
    assert validate_submission(path, fake_dataset / "sample_submission.csv").ok
    assert main(["submission", str(path), "--sample", str(fake_dataset / "sample_submission.csv")]) == 0


def test_save_submission_refuses_invalid_file(sample, tmp_path):
    pytest.importorskip("torch")
    from surfaceguard.inference import save_submission
    out = tmp_path / "submission.csv"
    sha = save_submission(_filled(sample), sample, str(out), H * W)
    assert len(sha) == 64 and out.exists()
    with pytest.raises(ValueError, match="invalid RLE"):
        save_submission(_filled(sample).assign(mask_rle=["1 5 3 3"] + [" "] * (len(sample) - 1)),
                        sample, str(tmp_path / "bad.csv"), H * W)
    assert not (tmp_path / "bad.csv").exists()
