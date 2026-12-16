"""Training loop, three-model comparison and submission (notebook sections 8-10).

CLI:
    python -m surfaceguard.train --input-root /path/to/competition --work-dir outputs            # full run plan
    python -m surfaceguard.train --runs unet_r34_fold0 --no-wandb                                  # single run
Set WANDB_API_KEY in the environment for W&B logging (never hard-code it).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from .config import COMPARE_RUNS, MAIN_RUNS, RUN_PLAN, Config
from .data import DataInfo, SegDS, Splits, TestDS, discover, make_splits, sample_weights, worker_init
from .inference import predict_stats, predict_test, save_submission
from .metrics import common_metrics, sweep_table, tune
from .models import EMA, SegLoss, build_model, load_checkpoint, net_forward, save_checkpoint


def seed_everything(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_scheduler(opt, max_lr, total_steps: int, pct_start: float = 0.1):
    """OneCycleLR that also works for very short runs.

    ``OneCycleLR`` divides by the length of each phase. The warm-up phase ends at step
    ``pct_start * total_steps - 1``, so with few steps (e.g. 10 steps and ``pct_start=0.1``) it has
    zero length and ``step()`` raises ``ZeroDivisionError``. For short runs the warm-up fraction is
    raised just enough for both phases to be non-empty; normal runs (hundreds of steps per epoch)
    keep the notebook's ``pct_start=0.1`` unchanged. Below 4 steps a constant LR is used.
    """
    if total_steps < 1:
        raise ValueError("no training steps: the training split is smaller than one batch "
                         "(reduce --batch-size or use more data)")
    if total_steps < 4:
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    pct = min(max(pct_start, 1.5 / total_steps), 0.5)
    return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=total_steps, pct_start=pct)


# ----------------------------------------------------------------------------- W&B
class LocalRun:
    """Stand-in when W&B is disabled: appends rows to local_<name>.jsonl. Not a W&B run."""

    def __init__(self, name, work):
        self.name, self.id, self.summary, self.path = name, None, {}, Path(work) / f"local_{name}.jsonl"

    def log(self, row):
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")

    def finish(self):
        pass


def wb_start(cfg: Config, name, config, job_type="train"):
    if not cfg.use_wandb or not os.environ.get("WANDB_API_KEY"):
        return LocalRun(name, cfg.work_dir)
    import wandb
    return wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=name, config=config,
                      job_type=job_type, reinit="finish_previous", dir=cfg.work_dir)


# ----------------------------------------------------------------------------- training
def train_job(cfg: Config, info: DataInfo, splits: Splits, name, arch, encoder, pretrained, up, fold, epochs,
              minutes, deadline=None):
    work, device = Path(cfg.work_dir), ("cuda" if torch.cuda.is_available() else "cpu")
    amp = device == "cuda"
    t0 = time.time()
    stop_at = t0 + minutes * 60 if deadline is None else min(t0 + minutes * 60, deadline)
    seed_everything(cfg.seed + fold)
    tr_idx, va_idx = splits.folds[fold]
    tr_ids, va_ids = [info.train_ids[i] for i in tr_idx], [info.train_ids[i] for i in va_idx]
    # Fold 0 selects checkpoints on the calibration half only; the holdout half stays unseen.
    sel = splits.cal_pos if fold == 0 else np.arange(len(va_idx))

    dl_tr = DataLoader(SegDS(info, tr_ids, True, cfg.crop_w), cfg.batch_size, drop_last=True,
                       sampler=WeightedRandomSampler(sample_weights(info, tr_ids), len(tr_ids), replacement=True),
                       num_workers=cfg.num_workers, pin_memory=amp, worker_init_fn=worker_init,
                       persistent_workers=cfg.num_workers > 0)
    dl_va = DataLoader(SegDS(info, va_ids, False), cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                       pin_memory=amp)

    model = build_model(arch, encoder, pretrained, 1 if info.is_gray else 3, len(info.defects), up).to(device)
    ema = EMA(model, cfg.ema_decay)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    lrs = [cfg.lr, cfg.lr * cfg.decoder_lr_mult] if pretrained else [cfg.lr * 2, cfg.lr * 2]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lrs[0]}, {"params": rest, "lr": lrs[1]}],
                            weight_decay=cfg.weight_decay)
    sched = make_scheduler(opt, lrs, epochs * len(dl_tr), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = SegLoss(cfg.lovasz_w, cfg.presence_w)

    run = wb_start(cfg, name, dict(arch=arch, encoder=encoder, pretrained=pretrained, up=up, fold=fold, epochs=epochs,
                                   batch_size=cfg.batch_size, lr_encoder=lrs[0], lr_decoder=lrs[1],
                                   weight_decay=cfg.weight_decay, ema_decay=cfg.ema_decay, seed=cfg.seed,
                                   loss="BCE+Dice+0.5Lovasz+0.3presenceBCE",
                                   train_n=len(tr_ids), selection_n=len(sel), valid_n=len(va_ids)))
    hist, best, bad, ep_times, ckpt = [], -1.0, 0, [], work / f"{name}.pt"
    try:
        for ep in range(epochs):
            if ep_times and time.time() + max(ep_times) * 1.05 > stop_at:
                print(f"{name}: time limit reached before epoch {ep + 1}")
                break
            t_ep, tot = time.time(), 0.0
            model.train()
            for x, m, c in tqdm(dl_tr, desc=f"{name} {ep + 1}/{epochs}", leave=False):
                x, m, c = x.to(device, non_blocking=True), m.to(device, non_blocking=True), c.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", enabled=amp):
                    seg, cls = net_forward(model, x)
                loss = criterion(seg.float(), cls.float(), m, c)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale_before:  # optimizer step was not skipped by AMP
                    sched.step()
                    ema.update(model)
                tot += loss.item()

            I, P, G, CP = predict_stats([ema.module], dl_va, device, tta=False)
            I, P, G, CP = I[:, sel], P[:, sel], G[sel], CP[sel]
            params_ep, tuned, _ = tune(I, P, G, CP, info.defects, info.canvas)
            met = common_metrics(params_ep, I, P, G, CP, info.defects, info.canvas)
            ep_sec = time.time() - t_ep
            ep_times.append(ep_sec)
            row = dict(epoch=ep + 1, train_loss=tot / len(dl_tr), val_score=tuned, val_dice=met["fg_dice"],
                       val_fp=met["fp_score"], val_empty=met["empty_acc"], val_pixel_f1=met["macro_pixel_f1"],
                       val_pixel_acc=met["pixel_accuracy"], val_presence_f1=met["macro_presence_f1"],
                       val_presence_acc=met["presence_accuracy"], lr=sched.get_last_lr()[0], sec=ep_sec)
            hist.append(row)
            run.log({**row, **{f"val_{k}": v for k, v in met.items() if k.startswith(("pixel_f1_", "presence_recall_"))}})
            print(f"{name} ep {ep + 1:02d} | loss {row['train_loss']:.4f} | score {tuned:.4f} | dice {met['fg_dice']:.4f}")
            if tuned > best:
                best, bad = tuned, 0
                save_checkpoint(ckpt, ema.module, arch, encoder, up, info.is_gray, pretrained, fold)
            else:
                bad += 1
                if bad >= cfg.patience:
                    print(f"{name}: early stopping")
                    break

        ema.module.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["state"])
        I, P, G, CP = predict_stats([ema.module], dl_va, device, tta=cfg.tta)
        np.savez_compressed(work / f"oof_{name}.npz", I=I, P=P, G=G, CP=CP, va_idx=va_idx)
        p_s, _, _ = tune(I[:, sel], P[:, sel], G[sel], CP[sel], info.defects, info.canvas)
        met_s = common_metrics(p_s, I[:, sel], P[:, sel], G[sel], CP[sel], info.defects, info.canvas)
        result = dict(arch=arch, encoder=encoder, pretrained=pretrained, fold=fold, epochs_run=len(hist),
                      minutes=(time.time() - t0) / 60, best_selection_score=best, selection_tta=met_s,
                      run_id=getattr(run, "id", None), history=hist)
        run.log({f"final_selection_{k}": v for k, v in met_s.items()})
        return result
    finally:
        run.finish()
        del model, ema, opt, dl_tr, dl_va
        gc.collect()
        if amp:
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- comparison / submission
def compare_models(cfg: Config, info: DataInfo, splits: Splits, results: dict) -> pd.DataFrame:
    """Tune each fold-0 model on the calibration half, score it on the untouched holdout half."""
    rows, work = [], Path(cfg.work_dir)
    for name in COMPARE_RUNS:
        f = work / f"oof_{name}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        assert (z["va_idx"] == splits.folds[0][1]).all()
        I, P, G, CP = z["I"], z["P"], z["G"], z["CP"]
        c, h = splits.cal_pos, splits.hold_pos
        params, _, _ = tune(I[:, c], P[:, c], G[c], CP[c], info.defects, info.canvas)
        met = common_metrics(params, I[:, h], P[:, h], G[h], CP[h], info.defects, info.canvas)
        r = results.get(name, {})
        rows.append(dict(run=name, wandb_id=r.get("run_id"), pretrained=r.get("pretrained"),
                         epochs=r.get("epochs_run"), **met))
    return pd.DataFrame(rows)


def ready_main_runs(work_dir, names) -> list:
    """Main (U-Net) runs that finished and left both a checkpoint and out-of-fold predictions."""
    work = Path(work_dir)
    return [n for n in names if (work / f"{n}.pt").exists() and (work / f"oof_{n}.npz").exists()]


def make_submission(cfg: Config, info: DataInfo, names, filename="submission.csv"):
    """Tune post-processing on pooled out-of-fold predictions of the main runs, then predict the test set."""
    work = Path(cfg.work_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = ready_main_runs(work, names)
    assert names, "no finished main-model run"
    parts = [np.load(work / f"oof_{n}.npz") for n in names]
    I = np.concatenate([p["I"] for p in parts], 1)
    P = np.concatenate([p["P"] for p in parts], 1)
    G = np.concatenate([p["G"] for p in parts], 0)
    CP = np.concatenate([p["CP"] for p in parts], 0)
    print(sweep_table(I, P, G, info.canvas).to_string(index=False))
    params, _, objective = tune(I, P, G, CP, info.defects, info.canvas)
    met = common_metrics(params, I, P, G, CP, info.defects, info.canvas)  # tuned on these images: optimistic

    models = [load_checkpoint(work / f"{n}.pt", device, len(info.defects)) for n in names]
    ids = sorted(info.test_imgs)
    pred = predict_test(models, TestDS(info, ids), ids, params, info.defects, device, cfg.tta,
                        cfg.batch_size, cfg.num_workers, info.rle_offset)
    out = info.sub.copy()
    out["mask_rle"] = [pred.get((i, d), " ") for i, d in zip(info.sub.image_id, info.sub.defect_type)]
    sha = save_submission(out, info.sub, str(work / filename), info.canvas)
    meta = dict(models=names, objective=objective, params=params, oof_tuned=met, oof_images=int(G.shape[0]), sha256=sha)
    (work / "params.json").write_text(json.dumps(meta, indent=2))
    (work / f"params_{len(names)}model.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv=None):
    cfg = Config()
    ap = argparse.ArgumentParser(description="Train SurfaceGuard models (run plan of the final notebook)")
    ap.add_argument("--input-root", default=cfg.input_root)
    ap.add_argument("--work-dir", default=cfg.work_dir)
    ap.add_argument("--runs", nargs="+", default=[p["name"] for p in RUN_PLAN], choices=[p["name"] for p in RUN_PLAN])
    ap.add_argument("--epochs", type=int, default=None, help="override epochs for every run (e.g. 1 for a smoke test)")
    ap.add_argument("--batch-size", type=int, default=cfg.batch_size)
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-submission", action="store_true")
    args = ap.parse_args(argv)

    cfg.input_root, cfg.work_dir = args.input_root, args.work_dir
    cfg.batch_size, cfg.num_workers, cfg.use_wandb = args.batch_size, args.num_workers, not args.no_wandb
    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    deadline = time.time() + cfg.session_hours * 3600

    info = discover(cfg.input_root)
    splits = make_splits(info, cfg.n_folds, cfg.seed)
    print(f"{len(info.train_imgs)} train / {len(info.test_imgs)} test | size {(info.h, info.w)} | gray {info.is_gray}")

    results, errors = {}, {}
    for plan in [p for p in RUN_PLAN if p["name"] in args.runs]:
        plan = dict(plan, epochs=args.epochs or plan["epochs"])
        try:
            results[plan["name"]] = train_job(cfg, info, splits, deadline=deadline - 25 * 60, **plan)
        except Exception as e:  # keep going so the other models still train
            errors[plan["name"]] = repr(e)
            traceback.print_exc()
    work = Path(cfg.work_dir)
    (work / "results.json").write_text(json.dumps(dict(results=results, errors=errors), indent=2, default=float))

    comparison = compare_models(cfg, info, splits, results)
    if len(comparison):
        comparison.to_csv(work / "model_comparison.csv", index=False)
        print(comparison[["run", "epochs", "score", "fg_dice", "macro_pixel_f1", "macro_presence_f1"]].round(4).to_string(index=False))
    if not args.no_submission:
        ready = ready_main_runs(work, [n for n in MAIN_RUNS if n in results])
        if ready:
            meta = make_submission(cfg, info, ready)
            print(f"submission from {meta['models']} | tuned OOF score {meta['oof_tuned']['score']:.4f} (not independent)")
        else:
            print(f"submission skipped: no finished U-Net run with a checkpoint in {work} "
                  f"(main runs: {', '.join(MAIN_RUNS)}; this invocation ran: {', '.join(args.runs)})")
    if errors:
        print("errors:", errors)


if __name__ == "__main__":
    main()
