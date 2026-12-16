"""Extract experiment records from the saved outputs of an executed Kaggle notebook.

Nothing is recomputed: every number comes from text the notebook printed during its Kaggle run.

    python scripts/extract_kaggle_run.py \
        notebooks/kaggle_runs/2026-11-30_three_model_comparison.ipynb \
        experiments/2026-11-30_three_model_comparison
"""
import ast
import json
import re
import sys
from pathlib import Path

import pandas as pd

ANSI = re.compile(r"\x1b\[[0-9;]*m")
EPOCH = re.compile(r"\] (\S+) (\{'epoch'.*\})\s*$")
RUN_URL = re.compile(r"View run (\S+) at: (https://wandb\.ai/\S+/runs/(\w+))")


def outputs(nb):
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            t = o.get("text") or o.get("data", {}).get("text/plain") or ""
            yield cell.get("execution_count"), ANSI.sub("", "".join(t) if isinstance(t, list) else t)


def parse_wrapped_frame(text):
    """Parse a pandas DataFrame repr that pandas wrapped across several column blocks."""
    blocks, cur = [], []
    for line in text.splitlines():
        if not line.strip() or line.startswith("["):
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(line.rstrip(" \\"))
    if cur:
        blocks.append(cur)
    frame = None
    for b in blocks:
        cols = b[0].split()
        rows = [r.split() for r in b[1:]]
        part = pd.DataFrame([r[1:] for r in rows], columns=cols, index=[int(r[0]) for r in rows])
        frame = part if frame is None else frame.join(part)
    for c in frame.columns:
        try:
            frame[c] = pd.to_numeric(frame[c])
        except (ValueError, TypeError):
            pass
    return frame


def main(nb_path, out_dir):
    nb = json.loads(Path(nb_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history, runs, comparison, holdout = {}, {}, None, None
    for _, text in outputs(nb):
        for line in text.splitlines():
            m = EPOCH.search(line)
            if m:
                row = ast.literal_eval(m.group(2))
                history.setdefault(m.group(1), []).append(row)
            m = RUN_URL.search(line)
            if m:
                runs[m.group(1)] = dict(run_id=m.group(3), url=m.group(2))
        if "cal_proxy" in text and "run_id" in text and "pixel_f1_defect_d" in text:
            comparison = parse_wrapped_frame(text)
        elif "pixel_accuracy" in text and "run_id" in text:
            holdout = parse_wrapped_frame(text)

    assert history and runs and comparison is not None, "expected outputs not found"
    # pandas hid some columns behind "..."; recover them from the later holdout table.
    comparison = comparison.drop(columns=["..."], errors="ignore")
    if holdout is not None:
        extra = [c for c in holdout.columns if c not in comparison.columns]
        comparison = comparison.merge(holdout[["model"] + extra], on="model", how="left")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "wandb_runs.json").write_text(json.dumps(runs, indent=2))
    comparison.to_csv(out / "model_comparison_holdout.csv", index=False)
    print(f"{len(history)} runs, {sum(map(len, history.values()))} epoch rows, comparison {comparison.shape} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
