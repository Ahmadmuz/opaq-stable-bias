# Bias measurement project — OpAQ (folder guide)

**Live atlas:** [ahmadmuz.github.io/opaq-stable-bias](https://ahmadmuz.github.io/opaq-stable-bias/)

All files for the Year 11 bias-measurement project: **Can the published OpAQ
designs detect a stable bias at all?**
Copied from the project workspace on 20 December 2026.

## What is in each folder

- `data/` — the source files, as downloaded from OSF (https://osf.io/ygnvb/):
  - `opaq_70a.csv` — the raw OpAQ file: 95,735 rows, 40 columns.
  - `opaq_results.xlsx` — the studies' results, as published.
  - `labels.txt` — the meaning of each column.
  - `analysis_script.R` — the authors' own R script.
- `scripts/` — the Python code:
  - `clean_opaq.py` — builds the clean file from the raw file.
  - `make_example_sheet.py` — builds the example data sheet (needs openpyxl).
  - `reliability_check.py` — the Week 1 reliability check.
  - `sim_recovery.py` — the Week 2 Part A simulation (pretend people, recovery).
  - `partb_model.py` — the Week 2 Part B model (logistic regression, 5 folds by question).
  - `make_progress_deck.py` — builds the Year 7 progress PowerPoint (needs python-pptx).
  - `make_progress_deck_year11.py` — builds the Year 11 progress PowerPoint, 18 slides (needs python-pptx and Pillow).
  - `week3_robustness.py` — the Week 3 Test 3 table and figure (splits r by study type).
  - `model_race.py` — the 14-model check with the honest rule (extends Day 2 Part B).
  - `model_race_drivers.py` — why the neural net went higher: feature-subset checks and the anchor split.
  - `model_race_by_subset.py` — the neural net checked on the 4 scores and the 3 study types.
  - `make_model_race_fig.py` — draws the Test 2 figure: all 23 models from `out/model_race.csv` and `out/model_race_gbdt.csv`.
  - `make_nn_subset_fig.py` — draws the round 1 Test 3 figure (simple model vs neural net by score and study type).
  - `model_race_gbdt.py` — gradient boosted trees (9 models) on the same rows, features and folds (needs scikit-learn and catboost).
  - `model_race_gbdt_why.py` — feature-subset check for the best tree model (CatBoost, depth 4).
  - `model_race_gbdt_by_subset.py` — CatBoost, depth 4, and the neural net on the 4 scores and the 3 study types.
  - `model_race_nn_tune.py` — the neural net tuned: 15 settings (8–128 units × 120–600 steps) against CatBoost (needs catboost).
  - `model_race_nn_tune_why.py` — feature-subset check for the best tuned net (128 units, 600 steps; needs catboost).
  - `model_race_nn_tune_by_subset.py` — the best tuned net (128 units, 600 steps) and CatBoost on the 4 scores and 3 study types, 16 groups (needs catboost; uses 4 worker processes).
  - `model_race_extra_feat.py` — check whether 4 extra feature groups help CatBoost, depth 4 (needs catboost; ~1.5 min).
  - `model_race_cat_tune.py` — round 4: 32 CatBoost settings against CatBoost, depth 4, with the honest rule (needs catboost; uses 4 worker processes; ~9 min).
  - `model_race_blend.py` — round 5: 5-seed average and 3 blends of CatBoost and the tuned net (needs catboost; ~9 min).
  - `model_race_blend2.py` — round 6: 6 more blends (weights, log-odds, a third model) (needs catboost and scikit-learn; ~10 min).
  - `model_race_stack.py` — round 7: 2 small stacked blends; the weights are learned on the training folds only (nested splits by question; needs catboost and scikit-learn; 4 worker processes; ~11 min).
  - `model_race_stack_by_subset.py` — round 8: the stacked blend S1 and the C3 blend on the 4 scores and 3 study types (16 groups), compared with CatBoost depth 4 and the tuned net, with the same honest rule (needs catboost and scikit-learn; 4 worker processes; ~70 min on this Mac).
  - `make_gbdt_subset_fig.py` — draws the Test 3 figure (simple model vs CatBoost by score and study type).
  - Extra checks of 23–24 December 2026 (all outputs have the `local_` prefix; full log in `out/local_report.md`):
    - `local_kumo_common.py`, `local_kumo_run.py` — the NVIDIA Kumo Tabular test (single table): data and 57 features, leakage checks, tuning on fold 4 only (`--mode inner`), the 5-fold run (`--mode final`) and `--mode combine` that writes the pooled summary with the paired gaps to all reference models (needs `structured-data-models` and PyTorch in `/tmp/kumo_env`; ran on the CPU).
    - `local_refs_oof.py` — out-of-fold predictions of the reference models (one earlier answer, simple logistic, CatBoost depth 4, tuned net, hist GBDT, 5-seed CatBoost depth 5, S1, C3) on the same rows and folds (needs catboost and scikit-learn; 5 workers; ~12 min).
    - `local_refs_cheap.py` — the first three of those columns only: one earlier answer, simple logistic, CatBoost depth 4 (~22 s).
    - `local_compare_round8.py` — compares the Round 8 re-run with the saved backup and writes `out/local_round8_compare.txt`.
    - `local_anchor_fair_label.py` — fair-label check: top third inside each (question, anchor group) on the 240 questions with both a low and a high anchor (needs catboost and scikit-learn; 4 workers; ~20 min).
    - `local_raw_class_check.py` — raw class rows in `data/opaq_70a.csv` vs the clean file.
    - `local_holdout_study.py` — held-out-studies check for S1 and C3: 5 folds by study (7 studies each), same honest rule, paired bootstrap over questions and over studies (needs catboost and scikit-learn; 5 workers; ~12 min).
- `out/` — what the code makes:
  - `opaq_clean.csv` — the clean data: 69,034 rows, 39 columns. **Use this file.**
  - `opaq_example_sheet.xlsx`, `opaq_example_rows.csv` — the example data sheet.
  - `reliability_by_study.csv`, `reliability_pairs.csv`, `reliability_summary.txt`
    — the Week 1 results. For the other 3 scores the same files carry the score
    name (for example `reliability_summary_restr_score.txt`).
  - `fig_reliability.png` — the Week 1 figure.
  - `week1_example.md` — the Week 1 worked example.
  - `sim_recovery.csv`, `sim_recovery_summary.txt`, `fig_sim_recovery.png` — Week 2 Part A results.
  - `partb_results.csv`, `partb_summary.txt`, `fig_partb.png` — Week 2 Part B results.
  - `week2_partb.md` — the Week 2 Part B 200-word summary and the updated three-predictions plan (earlier version; the current numbers are in `final_report.md`).
  - `week3_plan.md` — the Week 3 plan (Test 3, robustness), in simple steps.
  - `week3_summary.md` — Week 3 Test 3: prediction, 200-word summary, Tables A
    and B, and the three-sentence answer to the main question (earlier version,
    before the model checks; the current answer is in `final_report.md`).
  - `week3_table.csv` — 4 scores + 3 study types: model AUC, 95% CI, one-item
    AUC and reliability r.
  - `week3_by_type.csv` — reliability r by score × study type.
  - `fig_week3.png` — figure of model AUC by score and by study type.
  - `model_race.csv`, `model_race_summary.txt` — the 14-model check: AUC, 95% CI,
    gap to one earlier answer, and whether each model passes the rule.
  - `model_race_drivers.txt` — the extra checks that explain the neural net's AUC.
  - `model_race_by_subset.csv`, `model_race_by_subset_summary.txt` — the neural
    net by score and study type (10 of 16 groups pass the rule).
  - `fig_model_race.png` — figure of all 23 models (14 from round 1 + 9 tree models).
  - `fig_nn_by_subset.png` — figure of the simple model and the neural net by score and study type.
  - `model_race_gbdt.csv`, `model_race_gbdt_summary.txt` — the 9 gradient boosted
    tree models: AUC, 95% CI, gap to one earlier answer and to the neural net,
    and whether each passes the rule. Best: CatBoost, depth 4 (AUC .644).
  - `model_race_gbdt_why.txt` — feature-subset check for CatBoost, depth 4.
  - `model_race_gbdt_by_subset.csv`, `model_race_gbdt_by_subset_summary.txt` —
    CatBoost, depth 4, and the neural net by score and study type (CatBoost passes
    the rule in 12 of 16 groups; beats the net in 9 of 16).
  - `fig_gbdt_by_subset.png` — figure of the simple model and CatBoost by score and
    study type (Test 3 figure in the final report).
  - `model_race_nn_tune.csv`, `model_race_nn_tune_summary.txt` — the 15 tuned
    neural-net settings against CatBoost: AUC, 95% CI, gaps to one earlier answer,
    CatBoost and the untuned net, and whether each passes the rule. Best: 128 units,
    600 steps (AUC .647); none beats CatBoost (.644) by the rule.
  - `model_race_nn_tune_why.txt` — feature-subset check for the best tuned net.
  - `model_race_nn_tune_by_subset.csv`, `model_race_nn_tune_by_subset_summary.txt` —
    the tuned net and CatBoost in all 16 groups: AUC, 95% CI, paired gaps vs one
    earlier answer and vs CatBoost, and whether each rule holds (the tuned net
    passes the rule vs the simple model in 12 of 16 groups; beats CatBoost in 0
    of 16; CatBoost is clearly better in 3 lab cells).
  - `model_race_extra_feat_summary.txt` — do 4 extra feature groups help CatBoost,
    depth 4? (base .644; groups .640, .634, .644, .642: no gain).
  - `model_race_cat_tune.csv`, `model_race_cat_tune_summary.txt` — round 4: 32
    CatBoost settings: AUC, 95% CI, paired gaps vs one earlier answer, the simple
    model and CatBoost, depth 4, and whether each passes the rule. All 32 pass vs
    the simple model; 0 of 32 pass vs depth 4. Best point AUC: depth 5, 300 trees
    (.644, not clearly higher).
  - `model_race_blend.csv`, `model_race_blend_summary.txt` — round 5: 4 blends
    (5-seed average, probability average, rank average, 5-seed + tuned net).
  - `model_race_blend2.csv`, `model_race_blend2_summary.txt` — round 6: 6 more
    blends (weights 0.6/0.4 and 0.4/0.6, log-odds averages, 3-model averages).
    Across rounds 5–6: best point AUC .654 (C3, log-odds average of 5-seed
    CatBoost depth 5 and the tuned net); 0 of 10 pass vs depth 4; 2 of 10 pass vs
    the tuned net.
  - `model_race_stack.csv`, `model_race_stack_summary.txt` — round 7: 2 stacked
    blends (CatBoost depth 4 + tuned net; and + hist GBDT 31 leaves), with the
    learned weights per fold. S1 reaches .650 and passes the rule vs CatBoost,
    depth 4 (+.006 [+.000, +.015]) by a very small margin (+.0001 at the lower
    end); it does not clearly beat the tuned net. S2 (.648) does not pass.
  - `model_race_stack_by_subset.csv`, `model_race_stack_by_subset_summary.txt` —
    round 8: S1, C3, CatBoost depth 4 and the tuned net in the 16 groups
    (4 scores × all studies, online, lab, class): AUC, 95% range, paired gaps,
    the learned S1 weights per fold and the rule result for each group.
  - `final_report.md` — the final report (Day 1–3, 3-sentence answer, one figure
    per test).
  - Extra checks of 23–24 December 2026 — every new file has the `local_` prefix
    and is described in `local_report.md`:
    - `local_report.md` — the full log of the extra checks: commands, settings,
      every number, failures and what was not run.
    - `local_sim_recovery*`, `local_fig_sim_recovery*`,
      `local_anchor_within_question.txt`, `local_anchor_within_question.csv`,
      `local_check_folds.txt` — repeats of the Day 2 and Test 3 checks; the
      outputs are identical to the committed files.
    - `local_model_race_stack_by_subset.csv`,
      `local_model_race_stack_by_subset_summary.txt`,
      `local_round8_compare.txt` — the Round 8 re-run: the same 16 groups, all
      numbers identical to the saved results.
    - `local_kumo_tuning.jsonl`, `local_kumo_full_fold0.json` … `fold4.json`,
      `local_kumo_full_fold0_pred.csv` … `fold4_pred.csv`,
      `local_kumo_full_oof.csv`, `local_kumo_full_summary.txt`,
      `local_kumo_runs_note.txt`, `local_kumo_smoke_smoke_cpu.json` — the Kumo
      Tabular test (CPU): tuning on fold 4 only, the 5 fold AUCs, pooled AUC
      .628 [.590, .663], and the paired gaps to all reference models. The runs
      note has the MPS error, the stopped 8-estimator run and the no-out-of-
      memory note.
    - `local_refs_oof.csv`, `local_refs_oof_summary.txt`,
      `local_refs_cheap_summary.txt` — out-of-fold predictions and checks of
      the reference models.
    - `local_anchor_fair_label_summary.txt`,
      `local_anchor_fair_label_per_question.csv`,
      `local_anchor_fair_label_oof.csv` — the fair-label check (balance gap
      removed; AUCs .530 to .562).
    - `local_raw_class_check.txt` — raw class rows: 659 rows from 3 studies
      (Dohle 2021 has no true_value); clean file: 600 rows from 2 studies.
    - `local_holdout_studies_summary.txt`, `local_holdout_studies.csv` — the
      held-out-studies check for S1 and C3 (5 folds by study; S1 .560, C3 .556,
      both below CatBoost depth 4 .583; both fail the rule vs one earlier
      answer).
    - `local_backup/` — local-only copies of the committed `out/` files made
      before the checks (listed in `.gitignore`, not on GitHub).
  - `progress_deck_year7.pptx` — 11-slide PowerPoint: the project progress in simple
    words for Years 7+, with speaker notes on 8 of the 11 slides. The same deck is
    also in the chat app.
  - `progress_deck_year11.pptx` — 19-slide PowerPoint: the Year 11 progress report
    (Day 1, Test 1, Test 2 rounds 1–7, Test 3, code review), with speaker notes on
    18 of the 19 slides. The same deck is also in the chat app.
- `opaq_clean.csv` (top level) — an earlier copy of the clean file (40 columns,
  still has the empty `zsta` column). The current file is `out/opaq_clean.csv`.
  You can delete the old one.

## How to run the code

Open a terminal in this folder (the one that holds `data/`, `scripts/`, `out/`)
and run:

```
python3 scripts/clean_opaq.py         # raw -> out/opaq_clean.csv (checks the counts)
python3 scripts/reliability_check.py  # Week 1 reliability check -> files in out/
PYTHONPATH=/tmp/pylib python3 scripts/sim_recovery.py        # Week 2 Part A
PYTHONPATH=/tmp/pylib python3 scripts/sim_recovery.py 0.0    # zero-bias control
PYTHONPATH=/tmp/pylib python3 scripts/partb_model.py         # Week 2 Part B model
python3 scripts/make_progress_deck.py                        # Year 7 progress deck
python3 scripts/week3_robustness.py                          # Week 3 Test 3 table and figure
python3 scripts/model_race.py                                # 14-model check with the honest rule (~5 min)
python3 scripts/model_race_drivers.py                        # why the neural net went higher (~2 min)
python3 scripts/model_race_by_subset.py                      # neural net by score and study type (~8 min)
python3 scripts/make_model_race_fig.py                       # Test 2 figure (all 23 models)
python3 scripts/make_nn_subset_fig.py                        # round 1 subset figure
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_gbdt.py      # 9 gradient boosted tree models (~10 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_gbdt_why.py  # feature-subset check for CatBoost (~1 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_gbdt_by_subset.py  # CatBoost by score and type (~12 min)
python3 scripts/make_gbdt_subset_fig.py                      # Test 3 figure (simple model vs CatBoost)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_nn_tune.py  # 15 neural-net settings vs CatBoost (~15 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_nn_tune_why.py  # feature-subset check for the tuned net (~8 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_nn_tune_by_subset.py  # tuned net + CatBoost, 16 groups (~25 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_extra_feat.py       # do extra features help CatBoost? (~1.5 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_cat_tune.py         # round 4: 32 CatBoost settings (~9 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_blend.py            # round 5: 4 blends (~9 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_blend2.py           # round 6: 6 more blends (~10 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_stack.py            # round 7: 2 stacked blends (~11 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_stack_by_subset.py  # round 8: S1 and C3 in 16 groups (~70 min)
python3 scripts/make_progress_deck_year11.py                 # Year 11 progress deck (19 slides)
# extra checks of 23-24 December 2026 (results: out/local_*)
PYTHONPATH=/tmp/pylib_boost python3 scripts/local_compare_round8.py          # round 8 re-run vs saved (~0 s)
PYTHONPATH=/tmp/pylib_boost python3 scripts/local_raw_class_check.py        # raw class rows (~2 s)
PYTHONPATH=/tmp/pylib_boost python3 scripts/local_refs_cheap.py             # 3 reference columns (~22 s)
PYTHONPATH=/tmp/pylib_boost python3 scripts/local_refs_oof.py               # all reference OOF predictions (~12 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/local_anchor_fair_label.py      # fair-label check (~20 min)
PYTHONPATH=/tmp/pylib_boost python3 scripts/local_holdout_study.py          # held-out-studies check (~12 min)
HF_HOME=/tmp/hf_kumo /tmp/kumo_env/bin/python scripts/local_kumo_run.py --mode final --fold -1 --device cpu --size small --context 8000 --estimators 2 --batch 500 --threads 3 --tag full_small_c8000_e2   # Kumo 5 folds (~18 min)
HF_HOME=/tmp/hf_kumo /tmp/kumo_env/bin/python scripts/local_kumo_run.py --mode combine --device cpu --size small --context 8000 --estimators 2 --batch 500 --threads 1 --tag combine   # Kumo summary (~1 min)
```

For Kumo tuning, run the same script with `--mode inner` (one line per finished
run in `out/local_kumo_tuning.jsonl`); a quick check uses `--mode smoke`. The
values tried are in `out/local_report.md`. The `local_kumo_*` scripts need a
separate Python 3.12 environment with `structured-data-models` 0.4.0 and PyTorch
(`/tmp/kumo_env`, weights cached in `/tmp/hf_kumo`); Kumo ran on the CPU
because this Mac has no NVIDIA GPU. The other `local_*` scripts need catboost
and scikit-learn as above.

`clean_opaq.py` and `reliability_check.py` use only the Python standard
library. `partb_model.py` needs numpy; it draws the figure when matplotlib
is installed. `reliability_check.py` draws the figure as PNG when matplotlib is
installed, and as SVG when it is not. `make_example_sheet.py` needs openpyxl.
`week3_robustness.py` needs numpy and matplotlib (for the figure); it reads
the Week 1–2 outputs. `model_race.py`, `model_race_drivers.py` and
`model_race_by_subset.py` need numpy. `make_model_race_fig.py` and
`make_nn_subset_fig.py` need matplotlib; they read the CSV files in `out/`.
`model_race_gbdt.py` needs scikit-learn and catboost; `model_race_gbdt_why.py`,
`model_race_gbdt_by_subset.py`, `model_race_nn_tune.py`,
`model_race_nn_tune_why.py`, `model_race_nn_tune_by_subset.py`,
`model_race_extra_feat.py`, `model_race_cat_tune.py`, `model_race_blend.py` and
`model_race_blend2.py` need catboost; `model_race_blend2.py` and
`model_race_stack.py` and `model_race_stack_by_subset.py` also need
scikit-learn (example install: `python3 -m pip install --target /tmp/pylib_boost
scikit-learn catboost`). `make_gbdt_subset_fig.py` needs matplotlib.
`make_progress_deck_year11.py` needs python-pptx and Pillow. LightGBM and XGBoost need the libomp library, which
is not installed on this Mac, so they are not used.

## Run on Google Colab (cloud machine, no heat on your Mac)

You can run every script on a Google Colab machine instead of the M1.
Open the notebook:

https://colab.research.google.com/github/Ahmadmuz/opaq-stable-bias/blob/main/colab/opaq_run_all.ipynb

1. Pick the machine: **Runtime > Change runtime type > CPU** (free) or **GPU**.
2. Run the two setup cells (clone and packages, about 2 minutes).
3. Run the stage cells you need, one at a time.
4. Run the last cell to see what changed and to download `out/` as a zip.

What is in `colab/`:

- `opaq_run_all.ipynb` — the notebook: setup, 8 stage cells (stage 0 to
  stage 8), and the download cell. Every stage runs the same scripts as the
  "How to run the code" list above.
- `requirements.txt` — the extra Python packages: numpy, pandas, matplotlib,
  openpyxl, python-pptx, Pillow, scikit-learn, catboost. The M1 versions are
  listed in the file as a comment; the notebook installs current versions.

CPU or GPU:

- **CPU runtime (closest to the saved numbers).** The scripts run on the CPU,
  as on the M1. A Linux test (Python 3.12, numpy 2.5.5, scikit-learn 1.10.0,
  catboost 1.2.10) matched the simple logistic (.536756) and one-item
  (.518770) numbers exactly, but a CatBoost AUC moved a little (.643526 vs
  the saved .643764). Expect small differences in the `out/` files on
  another machine.
- **GPU runtime.** Kumo Tabular (stage 7) runs on the GPU. There you can set
  `KUMO_CONTEXT` to 16000 or 32000 and `KUMO_SIZE` to `"medium"` or
  `"large"`; these did not fit on the 8 GB M1.
- **CatBoost on the GPU (optional).** Set `USE_CATBOOST_GPU = True` in the
  setup cell of the notebook. CatBoost on the GPU is not deterministic, so
  numbers can differ a little from the saved CPU results. Some settings in
  round 4 (`subsample`, `rsm`, `Lossguide`) may not run on the GPU; use the
  CPU for `model_race_cat_tune.py`.
- The CatBoost GPU switch does not change the scripts:
  `scripts/colab_site/sitecustomize.py` reads `OPAQ_CATBOOST_GPU=1` and
  makes every `CatBoostClassifier` use `task_type="GPU"` (and
  `boosting_type="Plain"`, the CPU default). The notebook sets that variable
  and adds `scripts/colab_site` to `PYTHONPATH`. Because `PYTHONPATH` is
  inherited, the worker processes get the same setting.

Notes:

- On a free CPU runtime, run the long stages (5, 6 and 7) in a fresh
  runtime, one stage at a time. Do not use "Run all".
- Stage 7 installs `structured-data-models==0.4.0` (the M1 version; needs
  Python 3.11+ and PyTorch 2.7+; Colab has both) and downloads the
  Kumo-Tabular weights from Hugging Face into `/content/hf_kumo` (or your
  `HF_HOME`).
- `local_kumo_run.py` now reads peak memory the right way on Linux too
  (`ru_maxrss` is KiB on Linux and bytes on macOS).
- The notebook was written on 25 December 2026. The M1 numbers above are from
  the saved `out/` files; a Colab run was not checked on this machine.

## Paper

This folder contains the submission package for the Stage 1 re-analysis:

- `paper/MANUSCRIPT.md` — the manuscript, written for *Meta-Psychology* as an Original Article.
- `paper/VENUE.md` — the venue choice, checked facts and quotes, and the next-best fallback.
- `paper/COVER_LETTER.md` — the cover letter and public submission-form draft.
- `paper/CHECKLIST.md` — venue requirements, done/to-do marks, and the human steps (accounts, preprint, submission, email to the editor).
- `paper/trace_numbers.py` — checks every number in the manuscript against `out/` or `study/`; writes `paper/trace_numbers_report.txt`.

Run the number check from the repo root:

```
python3 paper/trace_numbers.py
```

The Stage 1 analysis itself is in `study/` (start with `study/REANALYSIS_REPORT.md` and `study/PREREGISTRATION_STAGE1.md`). The two-wave Stage 2 study has no manuscript; it needs a mentor and new data, and it has not started.

## Data credit

OpAQ: The Open Anchoring Quest (Röseler et al., 2022), CC BY 4.0 licence.
https://osf.io/ygnvb/

## Licence

The OpAQ files in `data/` come from the OSF project above and are CC BY 4.0:
keep the credit if you share them. The project's own text, figures and code
(the report, the scripts, the `out/` files) have no separate licence yet.
Ask the author before you reuse them.

## Slides

The Year 7 progress deck is `out/progress_deck_year7.pptx` in this folder
(rebuild it with `python3 scripts/make_progress_deck.py`).
The Year 11 progress deck is `out/progress_deck_year11.pptx` in this folder
(rebuild it with `python3 scripts/make_progress_deck_year11.py`).
The other three slide decks (Lesson 0, Week 1 study pack, What to do next) live in
the chat app, not in this folder.
