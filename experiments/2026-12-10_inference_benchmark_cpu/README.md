# 2026-12-10: CPU inference benchmark of the deployed checkpoint

Measured locally with `surfaceguard.benchmark` on the `unet_r34_fold0.pt` checkpoint downloaded from the
Hugging Face Space (U-Net ResNet34, scSE, 2x input, 24.55 M parameters). Raw output:
[`benchmark_unet_r34_fold0.json`](benchmark_unet_r34_fold0.json).

```bash
python -m surfaceguard.benchmark --checkpoint unet_r34_fold0.pt --batch-sizes 1 --tta both --iters 10 --warmup 2
```

Machine: Apple M1 laptop, 8 cores, macOS 26.3, Python 3.13.5, PyTorch 2.15.0 (CPU, 4 threads).
Input: one random 128 x 800 image per batch.

| TTA | Forward passes | Latency p50 | Latency p95 | Throughput | Peak process RSS |
|---|---|---|---|---|---|
| off | 1 | 1,040 ms | 2,034 ms | 0.82 img/s | 909 MB |
| on (4 flips) | 4 | 4,654 ms | 7,013 ms | 0.20 img/s | 987 MB |

Limitations: 10 timed iterations on a laptop that was also running other work, so p95 is noisy.
CPU latency only; the Space runs on ZeroGPU, which was not benchmarked here.
