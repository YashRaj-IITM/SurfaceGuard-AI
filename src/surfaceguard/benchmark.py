"""Inference latency and memory benchmark.

Times the same forward path the app and ``surfaceguard.inference`` use (``ens_forward``: optional
4-view flip TTA, fold ensemble, sigmoid) on random 128 x 800 inputs.

    # deployed model (download it first, see docs/local_deployment.md)
    python -m surfaceguard.benchmark --checkpoint deployment/unet_r34_fold0.pt --batch-sizes 1 8 --tta both
    # 2-fold ensemble
    python -m surfaceguard.benchmark --checkpoint outputs/unet_r34_fold0.pt outputs/unet_r34_fold1.pt
    # architecture only, random weights (no download)
    python -m surfaceguard.benchmark --arch FPN --encoder resnet18 --up 1 --json fpn.json

Latency is wall-clock per batch after warm-up (CUDA is synchronised before reading the clock).
Memory: on CUDA the peak allocated by PyTorch during the timed loop; on CPU the process's peak
resident set size (a high-water mark for the whole process, so it includes the Python runtime and
the loaded weights).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from typing import Dict, List, Sequence

import numpy as np
import torch

from .inference import ens_forward
from .models import build_model, load_checkpoint


def _peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10  # bytes on macOS, KiB on Linux


def environment(device: str) -> Dict:
    env = dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
               processor=platform.processor() or platform.machine(), cpu_count=os.cpu_count(),
               torch_threads=torch.get_num_threads(), device=device)
    if device.startswith("cuda"):
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def benchmark(models: Sequence[torch.nn.Module], batch_size: int = 1, tta: bool = True, iters: int = 20,
              warmup: int = 3, hw=(128, 800), in_ch: int = 1, device: str = "cpu") -> Dict:
    """Time ``iters`` batches of random images through ``ens_forward``; return latency and memory stats."""
    cuda = device.startswith("cuda")
    x = torch.randn(batch_size, in_ch, *hw, device=device)
    for _ in range(warmup):
        ens_forward(models, x, tta)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        seg, cls = ens_forward(models, x, tta)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    assert tuple(seg.shape) == (batch_size, seg.shape[1], *hw) and cls.shape[0] == batch_size
    t = np.array(times) * 1000
    views = len(models) * (4 if tta else 1)
    return dict(models=len(models), tta=tta, forward_passes_per_image=views, batch_size=batch_size, iters=iters,
                warmup=warmup, batch_ms_mean=float(t.mean()), batch_ms_p50=float(np.percentile(t, 50)),
                batch_ms_p95=float(np.percentile(t, 95)), ms_per_image=float(t.mean() / batch_size),
                images_per_s=float(1000 * batch_size / t.mean()),
                peak_memory_mb=float(torch.cuda.max_memory_allocated() / 2 ** 20) if cuda else _peak_rss_mb(),
                memory_kind="cuda_peak_allocated" if cuda else "process_peak_rss")


def format_table(rows: Sequence[Dict]) -> str:
    head = f"{'models':>6} {'tta':>5} {'batch':>5} {'ms/batch p50':>13} {'p95':>8} {'ms/img':>8} {'img/s':>7} {'peak MB':>8}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['models']:>6} {str(r['tta']):>5} {r['batch_size']:>5} {r['batch_ms_p50']:>13.1f} "
                     f"{r['batch_ms_p95']:>8.1f} {r['ms_per_image']:>8.1f} {r['images_per_s']:>7.2f} "
                     f"{r['peak_memory_mb']:>8.0f}")
    return "\n".join(lines)


def main(argv=None) -> Dict:
    ap = argparse.ArgumentParser(description="SurfaceGuard inference latency / memory benchmark")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", nargs="+", help="checkpoint(s); several are ensembled like the app does")
    src.add_argument("--arch", default="Unet", help="architecture with random weights when no checkpoint is given")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--up", type=int, default=2)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    ap.add_argument("--tta", choices=["on", "off", "both"], default="both")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--height", type=int, default=128)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--json", default=None, help="write results and environment to this file")
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.checkpoint:
        models = [load_checkpoint(p, args.device) for p in args.checkpoint]
        source = dict(checkpoints=[os.path.basename(p) for p in args.checkpoint])
    else:
        models = [build_model(args.arch, args.encoder, False, up=args.up).to(args.device).eval()]
        source = dict(arch=args.arch, encoder=args.encoder, up=args.up, weights="random")
    in_ch = next(models[0].parameters()).shape[1]  # first conv weight: (out, in, k, k)
    params_m = sum(p.numel() for p in models[0].parameters()) / 1e6
    ttas = {"on": [True], "off": [False], "both": [False, True]}[args.tta]
    rows = [benchmark(models, b, t, args.iters, args.warmup, (args.height, args.width), in_ch, args.device)
            for t in ttas for b in args.batch_sizes]
    out = dict(source=source, parameters_m_per_model=round(params_m, 2), input_hw=[args.height, args.width],
               environment=environment(args.device), results=rows)
    print(json.dumps(dict(source=source, environment=out["environment"]), indent=None))
    print(format_table(rows))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    main()
