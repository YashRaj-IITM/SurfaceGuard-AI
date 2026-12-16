# Reports

| File | Pages | SHA-256 | Status |
|---|---|---|---|
| [`SurfaceGuard_AI_23f2004827_Report.pdf`](SurfaceGuard_AI_23f2004827_Report.pdf) | 6 | `81df87b53c83ce02212cde8be21a2c46955373e3e668d2f50812e537a3ee1352` | **Canonical technical report** — exact, unmodified byte-for-byte copy of `23f2004827_DG_T32026 (4).pdf`. |

*Earlier report versions (the pre-execution 6-page report and the 15-page draft) were removed from the working tree and remain preserved in Git history (`31428ed`, `8e5ed6e`, `bf1d423`, `c56d16f`).*

## Verification against the executed final notebook (`2026-11-30`)

* **Length and identity:** exactly 6 pages (`1 / 6` to `6 / 6`); authored by **Yash Raj (`23f2004827`)**, IIT Madras BS (BSDA2001P, T3-2026).
* **Consistent with [`notebooks/DL-23f2004827-notebook-t32026-final.ipynb`](../notebooks/DL-23f2004827-notebook-t32026-final.ipynb) and [`experiments/2026-12-10_final_two_fold_run/`](../experiments/2026-12-10_final_two_fold_run/):**
  dataset statistics (`11,393 / 3,000` images, `48.4%` defect-free, class frequencies, median mask areas, `705` images shared by `defect_c` and `defect_d`), splits (`9,114 / 2,279`; `1,139 / 1,140`), parameter counts, learning rates, epochs and training times (`223 + 222 / 19 / 15` min, `8 h 12 min` total), holdout metrics (`0.7430 / 0.6936 / 0.5472` and all secondary metrics), pooled 2-fold OOF `0.7431` (with tuning-optimism caveat), per-class table and thresholds, Dice-zero rates (`30.9% / 34.9% / ~8%`), global threshold sweep (`0.741 / 0.723 / 0.460`), and the `30,722 px` `defect_c` false positive.

## Provenance and disclosure notes (kept in repository documentation)

Because the canonical PDF is kept untouched byte-for-byte, the two notes below are recorded here rather than edited into the PDF:

1. **Unsupported / ambiguous leaderboard attribution (§5 "Kaggle", §7 "Validation design matters"):**
   The report states that the submitted 2-fold U-Net ResNet34 ensemble scored `0.6838` on the Kaggle public leaderboard (rank `491`) with an out-of-fold score of `0.7313`. That `0.6838` / `0.7313` OOF figure belongs to an **earlier `2026-11-18` two-fold run**, whereas the executed `2026-12-10` final notebook reports **`0.7431`** pooled 2-fold OOF and prints no Kaggle leaderboard score. The `0.6838` leaderboard score is therefore **not** attributable to the `2026-12-10` checkpoints documented in `experiments/2026-12-10_final_two_fold_run/`.
2. **AI-assistance disclosure:**
   The PDF does not contain an AI-assistance statement. As disclosed in [`README.md`](../README.md), code modularization, documentation, verification, and editing were AI-assisted (Claude and Antigravity), and all reported metrics come exclusively from completed Kaggle runs.
