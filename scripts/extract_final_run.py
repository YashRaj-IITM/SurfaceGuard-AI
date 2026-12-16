"""Extract experiment records from the executed final notebook (Kaggle run of 2026-11-30).

    python scripts/extract_final_run.py notebooks/DL-23f2004827-notebook-t32026-final.ipynb \
        experiments/2026-12-10_final_two_fold_run

Everything written is parsed from the notebook's saved outputs; nothing is recomputed.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import re
import sys
from pathlib import Path

WANDB = "https://wandb.ai/23f2004827-dl-genai-project/23f2004827-t32026/runs/"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def cell_text(cell) -> str:
    parts = []
    for o in cell.get("outputs", []):
        parts.append("".join(o.get("text", "")))
        parts.append("".join(o.get("data", {}).get("text/plain", "")))
    text = ANSI.sub("", "\n".join(parts))
    return re.sub(r"\r[^\n]*", "", text)


def table(text: str, first_col: str):
    """Parse a pandas ``to_string`` table that starts with a header line beginning with ``first_col``."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(first_col))
    header = lines[start].split()
    rows = []
    for line in lines[start + 1:]:
        if not line.strip() or line.startswith(("<", "[", "wandb")):
            break
        vals = line.split()
        name_len = len(vals) - (len(header) - 1)
        rows.append([" ".join(vals[:name_len])] + vals[name_len:])
    return header, rows


def write_csv(path: Path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(nb_path: str, out_dir: str):
    nb = json.load(open(nb_path))
    cells = nb["cells"]
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    run = cell_text(cells[21])

    # per-epoch history, attributed to the run announced by the preceding "== <name>:" line
    hist, current = [], None
    for line in run.splitlines():
        m = re.search(r"== (\w+): \w", line)
        if m and "epochs |" not in line:
            current = m.group(1)
        m = re.search(r"ep (\d+) \| loss ([\d.]+) \| score ([\d.]+) \(dice ([\d.]+), fp ([\d.]+), empty ([\d.]+)\) \| "
                      r"pixF1 ([\d.]+) \| presF1 ([\d.]+) \| (\d\d:\d\d:\d\d)", line)
        if m and current:
            hist.append([current, *m.groups()])
    write_csv(out / "epoch_history.csv", ["run", "epoch", "train_loss", "selection_score", "fg_dice", "fp_score",
                                         "empty_acc", "pixel_f1", "presence_f1", "epoch_time"], hist)

    # W&B run ids
    runs = dict(re.findall(r"W&B (\w+): online (\w+)", run))
    json.dump({k: dict(run_id=v, url=WANDB + v) for k, v in runs.items()}, open(out / "wandb_runs.json", "w"), indent=2)

    # post-processing parameters and OOF summaries for the 1- and 2-model submissions
    blocks = re.split(r"(?=\n[^\n]*submission\.csv written)", run)
    subs = []
    for m in re.finditer(r"((?:\[[^\]]+\] defect_\w \{[^}]+\}\n){4})\[[^\]]+\] ([\w+]+) \| out-of-fold images (\d+) \| "
                         r"objective (\w+) \| score ([\d.]+) \(dice ([\d.]+), fp ([\d.]+), empty ([\d.]+)\) \| pixel F1 ([\d.]+)",
                         run):
        params = {d: json.loads(p.replace("'", '"')) for d, p in re.findall(r"(defect_\w) (\{[^}]+\})", m.group(1))}
        subs.append(dict(models=m.group(2).split("+"), oof_images=int(m.group(3)), objective=m.group(4),
                         oof_tuned=dict(score=float(m.group(5)), fg_dice=float(m.group(6)), fp_score=float(m.group(7)),
                                        empty_acc=float(m.group(8)), macro_pixel_f1=float(m.group(9))),
                         params=params, note="tuned on these out-of-fold images: optimistic, not independent"))
    rates = re.findall(r"predicted defect rate: (\{[^}]+\})", run)
    for s, r in zip(subs, rates):
        s["predicted_test_defect_rate"] = json.loads(r.replace("'", '"'))
    wb2 = run[run.find("Syncing run submission_2model"):] if "submission_2model" in run else ""
    if subs and wb2:
        subs[-1]["wandb_summary_oof_tuned"] = {k: float(v) for k, v in re.findall(r"wandb:\s+oof_tuned_(\w+) ([\d.]+)", wb2)}
    json.dump(subs, open(out / "submissions_oof.json", "w"), indent=2)
    _ = blocks

    # holdout comparison (cell 25), training summary (cell 23), per-class OOF (cell 27), Dice=0 rates
    h, rows = table(cell_text(cells[25]), "model")
    write_csv(out / "holdout_comparison.csv", h, rows)
    h, rows = table(cell_text(cells[23]), "run")
    write_csv(out / "training_summary.csv", h, rows)
    oof = cell_text(cells[27])
    h, rows = table(oof, "defect")
    write_csv(out / "oof_per_class_2model.csv", h, rows)
    zero = re.findall(r"(defect_\w): Dice = 0 on ([\d.]+)% of defective images", oof)
    json.dump({d: float(p) for d, p in zero}, open(out / "oof_dice_zero_rate_pct.json", "w"), indent=2)

    summary = cell_text(cells[31])
    (out / "run_summary.txt").write_text(summary[summary.find("====="):].strip() + "\n")

    # figures saved by the notebook (PNG outputs), named by section
    # Charts only. Figures that show competition images (EDA sample strips, error-analysis and test-prediction
    # strips: cell 9 figure 3, cell 29, cell 31 figure 2) are not exported; they stay inside the notebook.
    names = {9: "eda", 23: "training_curves", 25: "holdout_comparison", 27: "oof_analysis", 31: "test_predictions"}
    skip = {(9, 3), (31, 2)}
    n = 0
    for i, name in names.items():
        k = 0
        for o in cells[i].get("outputs", []):
            png = o.get("data", {}).get("image/png")
            if png:
                k += 1
                if (i, k) in skip:
                    continue
                (out / "figures" / f"{i:02d}_{name}_{k}.png").write_bytes(base64.b64decode("".join(png)))
                n += 1
    pm = nb["metadata"].get("papermill", {})
    json.dump(dict(notebook=str(nb_path), papermill_start=pm.get("start_time"), papermill_end=pm.get("end_time"),
                   duration_h=round((pm.get("duration") or 0) / 3600, 2), epochs_parsed=len(hist), figures=n),
              open(out / "provenance.json", "w"), indent=2)
    print(f"{out}: {len(hist)} epoch rows, {len(runs)} W&B runs, {len(subs)} submissions, {n} figures")


if __name__ == "__main__":
    main(*sys.argv[1:3])
