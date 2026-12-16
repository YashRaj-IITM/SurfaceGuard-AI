"""Dataset / annotation integrity checks on a synthetic dataset."""
import pandas as pd

from surfaceguard.validation import main, rle_problem, validate_dataset

CANVAS = 128 * 800


def test_clean_dataset_passes(fake_dataset):
    rep = validate_dataset(str(fake_dataset), full=True)
    assert rep.ok, rep.summary()
    assert rep.stats["train_images"] == 40 and rep.stats["test_images"] == 6
    assert rep.stats["positive_masks"] == 32 and rep.stats["defect_free_images"] == 8
    assert rep.stats["rle_offset"] == 1 and rep.stats["image_sizes"] == {"128x800": 46}


def test_extra_train_columns_are_allowed(fake_dataset):
    # The real train.csv has width/height columns next to image_id, defect_type, mask_rle.
    tr = pd.read_csv(fake_dataset / "train.csv", keep_default_na=False)
    tr["width"], tr["height"] = 800, 128
    tr.to_csv(fake_dataset / "train.csv", index=False)
    rep = validate_dataset(str(fake_dataset))
    assert rep.ok, rep.summary()
    assert rep.stats["extra_train_columns"] == ["width", "height"]
    tr.drop(columns="mask_rle").to_csv(fake_dataset / "train.csv", index=False)
    assert any("lacks required columns" in e for e in validate_dataset(str(fake_dataset)).errors)


def test_cli_exit_codes(fake_dataset, capsys):
    assert main(["dataset", "--input-root", str(fake_dataset)]) == 0
    (fake_dataset / "train.csv").unlink()
    assert main(["dataset", "--input-root", str(fake_dataset)]) == 1
    assert "train.csv not found" in capsys.readouterr().out


def test_detects_annotation_problems(fake_dataset):
    tr = pd.read_csv(fake_dataset / "train.csv", keep_default_na=False)
    extra = pd.DataFrame([("ghost", "defect_a", "1 5"),             # image file missing
                          ("tr001", "defect_z", ""),                # unknown class
                          ("tr002", "defect_c", "1 5 3 3"),         # overlapping runs
                          ("tr003", "defect_d", f"{CANVAS} 5")],    # outside the image
                         columns=tr.columns)
    pd.concat([tr, extra]).to_csv(fake_dataset / "train.csv", index=False)
    errors = " | ".join(validate_dataset(str(fake_dataset)).errors)
    assert "no file in train/" in errors and "unknown defect types" in errors
    assert "malformed RLE" in errors and "share an (image_id, defect_type)" in errors


def test_detects_test_set_mismatch(fake_dataset):
    (fake_dataset / "test" / "te00.jpg").unlink()
    rep = validate_dataset(str(fake_dataset))
    assert not rep.ok and any("do not match test" in e for e in rep.errors)


def test_rle_problem():
    assert rle_problem("1 5 10 3", CANVAS) is None
    assert rle_problem("1 5 3", CANVAS) == "odd number of values"
    assert rle_problem("0 5", CANVAS) == "negative start or non-positive length"
    assert rle_problem("0 5", CANVAS, offset=0) is None
    assert rle_problem("a 5", CANVAS) == "non-integer value"
