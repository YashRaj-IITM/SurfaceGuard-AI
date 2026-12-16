"""Benchmark utility on a tiny random model (seconds on CPU)."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from surfaceguard.benchmark import benchmark, format_table, main  # noqa: E402
from surfaceguard.models import build_model, save_checkpoint  # noqa: E402


def test_benchmark_stats():
    model = build_model("ScratchUNet", "custom", False).eval()
    r = benchmark([model], batch_size=2, tta=True, iters=2, warmup=1, hw=(64, 128))
    assert r["forward_passes_per_image"] == 4 and r["batch_size"] == 2
    assert 0 < r["batch_ms_p50"] <= r["batch_ms_p95"] * 1.0001
    assert r["images_per_s"] > 0 and r["peak_memory_mb"] > 0 and r["memory_kind"] == "process_peak_rss"
    assert "ms/img" in format_table([r])


def test_cli_with_checkpoint_ensemble(tmp_path):
    path = tmp_path / "scratch.pt"
    save_checkpoint(path, build_model("ScratchUNet", "custom", False), "ScratchUNet", "custom", 1, True, False, 0)
    out = tmp_path / "bench.json"
    res = main(["--checkpoint", str(path), str(path), "--tta", "both", "--iters", "1", "--warmup", "0",
                "--height", "64", "--width", "128", "--json", str(out)])
    assert [r["forward_passes_per_image"] for r in res["results"]] == [2, 8]
    saved = json.loads(out.read_text())
    assert saved["source"]["checkpoints"] == ["scratch.pt", "scratch.pt"]
    assert saved["environment"]["torch"] == torch.__version__
