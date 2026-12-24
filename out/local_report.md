# Local checks and Kumo Tabular test — 23–24 December 2026

Working copy: the project folder synced with GitHub `Ahmadmuz/opaq-stable-bias`,
branch `main`, commit `d6f80ac` (the local branch was fast-forwarded to it; nothing
was committed or pushed).

Machine: Apple M1 MacBook Air, macOS 26.7.3, arm64, 8 logical CPUs, 8 GB RAM,
**no NVIDIA GPU and no CUDA**. `nvidia-smi` does not exist, and PyTorch reports
`torch.cuda.is_available() == False`. A CUDA PyTorch build cannot be installed on
macOS arm64 (PyTorch publishes CUDA builds for Linux/Windows only), so the
PyTorch used here is the macOS arm64 build, and all Kumo runs ran on the CPU.

## Setup

- Main environment (already on disk from earlier rounds): Python 3.9.6 with
  `PYTHONPATH=/tmp/pylib_boost`: numpy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1,
  catboost 1.2.10, matplotlib 3.9.4, Pillow, python-pptx. Nothing new needed.
- Kumo environment: `/opt/homebrew/bin/python3.12 -m venv /tmp/kumo_env` (Python
  3.12.13), then
  `/tmp/kumo_env/bin/pip install structured-data-models pandas scikit-learn`.
  Installed: `structured-data-models 0.4.0` (import name `sdm`, provides
  `sdm.models.KumoTabular`), torch 2.16.0, numpy 2.5.5, pandas 3.1.2, pyarrow
  27.0.0, huggingface_hub 2.8.0. Model weights were cached in `HF_HOME=/tmp/hf_kumo`
  (`nvidia/Kumo-Tabular`, `small/classifier.pt`, 110 MB, downloaded on first use).
- Kumo device check: `cuda=False`, `mps=True` (Apple GPU via Metal). Running
  `sdm` on `device="mps"` fails at once in `sdm.TableTensor.from_pandas` (and
  also when moving a CPU table with `.to("mps")`):
  `TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework
  doesn't support float64.` The package documentation says CPU and Apple silicon
  work for small examples and an NVIDIA GPU is needed for larger tables. So the
  Kumo runs used `device="cpu"`.
- The existing committed `out/` files were copied to `out/local_backup/` before
  any script could overwrite them. Every new result is saved as `out/local_*`.
  The committed outputs were restored from git after the checks.

---

## Task 1 — Reproduce the three checks

All four runs were made from the project root with `PYTHONPATH=/tmp/pylib_boost`
and exited with code 0:

```
python3 scripts/sim_recovery.py          # 3.2 s
python3 scripts/sim_recovery.py 0.0      # 2.0 s
python3 scripts/check_anchor_within_question.py
python3 scripts/check_folds.py
```

Results: **every output is byte-identical to the committed file** (`diff` empty;
the two PNGs have the same md5).

| Check | Committed numbers | This run | Match |
|---|---|---|---|
| Simulation recovery (score; all 4 scores equal) | .768, .838, .861, .872, .882 for n = 1, 3, 6, 12, 24 | .768, .838, .861, .872, .882 | exact |
| Zero-bias control (SD of measured pull) | .119, .073, .054, .042, .034 | .119, .073, .054, .042, .034 | exact |
| Anchor split, 240 questions (score) | low .375 vs high .288; low higher 140/240; within-question AUC .370; weighted diff −.018 | low .375 vs high .288; low higher 140/240; within-question AUC .370; weighted diff −.018 [−.098, +.068] | exact |
| Anchor split, other scores | restr_score low .368 / high .294, 141/240, AUC .313; adjustment same as score; absadjustment low .371 / high .301, 134/240, AUC .214, weighted +.123 | same | exact |
| Fold check, 16 groups | all 60,343 rows / 351 questions; online 45,526 / 287; lab 14,221 / 58; class 596 / 6; max feature shift 0.0 everywhere; Round 8 reference difference 4.9e-05 | same (max shift 0.0 in all 16 groups; reference difference 4.9e-05) | exact |

Saved: `out/local_sim_recovery.csv`, `out/local_sim_recovery_summary.txt`,
`out/local_fig_sim_recovery.png`, `out/local_sim_recovery_zero.csv`,
`out/local_sim_recovery_zero_summary.txt`, `out/local_fig_sim_recovery_zero.png`,
`out/local_anchor_within_question.txt`, `out/local_anchor_within_question.csv`,
`out/local_check_folds.txt`.

---

## Task 2 — Round 8 re-run (16 groups)

- Backups of the committed files: `out/local_backup/model_race_stack_by_subset.csv`
  and `out/local_backup/model_race_stack_by_subset_summary.txt`. The committed
  CSV had md5 `750900962beaa6460ee1165d50c5acee` before the run, same as the
  backup.
- The old partial file `/tmp/model_race_stack_by_subset_partial.jsonl` did not
  exist and was not needed. The script keeps its checkpoint in
  `$TMPDIR/model_race_stack_by_subset_partial.jsonl` and removes it at the end.
- Command: `PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_stack_by_subset.py`
  (same script and steps as the saved run). The script saves each finished
  group to the checkpoint. The run took about 3 hours 45 minutes on this machine
  because it shared the CPU with the reference and fair-label scripts (the task
  note estimated about 70 minutes for the saved run). The first attempt stopped
  at 15 of 16 groups when the computer paused; the resumed run reused the 15
  saved groups, finished the last group (class × absadjustment) in 12 s, and
  wrote both output files (exit 0).
- New outputs copied to `out/local_model_race_stack_by_subset.csv` and
  `out/local_model_race_stack_by_subset_summary.txt`. The committed originals
  were restored with `git checkout -- out/model_race_stack_by_subset.csv
  out/model_race_stack_by_subset_summary.txt` (`git status` clean for both).
- Comparison: `python3 scripts/local_compare_round8.py` →
  `out/local_round8_compare.txt` (compares the backup CSV with the new CSV).

Comparison result: **all 16 groups match the saved results exactly.**

- Numeric columns (35: rows, questions, AUCs, bootstrap bounds, gaps, mean
  weights): largest absolute difference **0.000e+00** in every column.
- Text columns (S1 weights per fold, fold AUC lists of S1 and C3): **0 of 16**
  groups differ.
- Rule flags: **0** differences.

| Rule (honest rule, per group) | New file | Old file |
|---|---|---|
| S1 passes vs simple | 12/16 | 12/16 |
| S1 beats CatBoost depth 4 | 2/16 | 2/16 |
| CatBoost depth 4 beats S1 | 1/16 | 1/16 |
| S1 beats tuned net | 3/16 | 3/16 |
| tuned net beats S1 | 0/16 | 0/16 |
| S1 beats C3 | 0/16 | 0/16 |
| C3 beats S1 | 2/16 | 2/16 |
| C3 passes vs simple | 12/16 | 12/16 |
| C3 beats CatBoost depth 4 | 1/16 | 1/16 |
| CatBoost depth 4 beats C3 | 2/16 | 2/16 |
| C3 beats tuned net | 10/16 | 10/16 |
| tuned net beats C3 | 0/16 | 0/16 |

- S1 passes vs the simple model in all 4 groups of `all`, all 4 of `online` and
  all 4 of `lab`, and in 0 of 4 of `class` (same for C3).
- S1 beats CatBoost depth 4 in: all × score, online × absadjustment. CatBoost
  depth 4 is clearly better in: lab × absadjustment. Not clearly different:
  13 groups.
- S1 beats the tuned net in: online × absadjustment, lab × score, lab ×
  adjustment. The net is never clearly better.
- S1 beats C3 in 0 groups; C3 beats S1 in: all × adjustment, lab ×
  absadjustment. Not clearly different: 14 groups.
- C3 beats CatBoost depth 4 in: all × adjustment. CatBoost depth 4 is clearly
  better than C3 in: lab × score, lab × adjustment.
- Key numbers in all × score (identical old and new): S1 .650129, C3 .653661,
  CatBoost depth 4 .643764, tuned net .646507, simple logistic .536756, one
  earlier answer .518770.

Saved: `out/local_model_race_stack_by_subset.csv`,
`out/local_model_race_stack_by_subset_summary.txt`, `out/local_round8_compare.txt`.

---

## Task 3 — NVIDIA Kumo Tabular test (single table, Kumo Tabular only)

Scripts: `scripts/local_kumo_common.py` (data, 57 features, leakage checks) and
`scripts/local_kumo_run.py` (modes `inner`, `final`, `combine`); reference
predictions: `scripts/local_refs_cheap.py` and `scripts/local_refs_oof.py`.

### Setup shared with Round 8

- Same 60,343 person-question rows, score-column top-third label (20,123 rows
  labelled 1), 351 questions, 35 studies, 8,522 people, 5 folds by question
  (seed 20261220); same 57 feature columns as S1; features rebuilt inside each
  fold from the 4 training folds only (`split_features`).
- Leakage checks made in every inner and final run (all passed):
  - replacing all held-out fold pull ranks with 12345 changed **no** feature
    value (max shift 0.0);
  - the context rows and the query rows share **no** question and no row;
  - the context is drawn only from the training folds (8,000 rows, seed 20261220,
    the same draw as `kumo_fold_eval.py`), covering 280-281 of the training
    questions, with top-third share .327-.334 (test folds .333-.334).
- One `model.fit` call per fold, then `model.predict` in batches of 500 rows to
  score **every** row of the held-out fold (no random sample).

### Tuning — validation split inside the training folds only

Inner split: fit on question folds 1, 2, 3 (36,887 rows); validate on question
fold 4 (11,273 rows, 70 questions). Outer fold 0 is not used at all. Simple
logistic on this split: AUC .5492; one earlier answer: .5262. Each finished run
is one line in `out/local_kumo_tuning.jsonl` (3 lines); the stopped 8-estimator
run has no line there (its log tail is copied into `out/local_kumo_runs_note.txt`).

| Run | size | context rows | estimators | Inner-val AUC | Fit s | Predict s | Peak RSS MB |
|---|---|---|---|---|---|---|---|
| `inner_small_c2000_e2` | small | 2,000 | 2 | .6193 | 51.7 | 159.5 | 1,016 |
| `inner_small_c8000_e2` | small | 8,000 | 2 | **.6360** | 253.3 | 82.5 | 2,665 |
| `inner_small_c2000_e4` | small | 2,000 | 4 | .6186 | 18.0 | 284.8 | 1,811 |
| `inner_small_c2000_e8` | small | 2,000 | 8 | — | 157.1 | stopped (2,500/11,273 rows) | — |

- More context helped: 2k → 8k raised the inner-val AUC by +.017.
- More estimators at 2k context did not help: 4 estimators .6186 vs 2 estimators
  .6193. The 8-estimator run was stopped during prediction to free the CPU for
  the Round 8 re-run and the 5-fold Kumo run: 322 s into the run, after the fit
  (157.1 s) and 2,500 of 11,273 validation rows predicted. Every estimator adds
  prediction time (4 estimators took 285 s vs 160 s for 2 on the same rows).
- **Chosen setting (fixed before any outer fold was scored): size small,
  2 estimators, 8,000-row context, batch 500, seed 20261220, CPU.** Reason: the
  best inner-validation AUC among the settings that fit the CPU time budget; 8k
  context is the largest context tested (and it needs 2.7-4.5 GB RAM on this
  8 GB machine).
- Not run: 16k and 32k context, and the medium/large sizes. On this CPU-only
  machine the 8k fit already took 46-253 s and up to 4.5 GB RSS per fold;
  16k/32k would need more memory and time than available here, and
  medium/large have 2-4× more layers/width. There was no GPU memory to size
  against because CUDA is not available on this machine.
- Out-of-memory failures: **none** in any Kumo run (smoke, tuning or final).
  The largest memory use was 4,522.6 MB RSS in the 5-fold run (fold 0:
  3,121.6 MB); the inner 8k run used 2,665 MB. The MPS error text and the
  stopped 8-estimator log lines are saved in `out/local_kumo_runs_note.txt`.
- `out/local_kumo_smoke_smoke_cpu.json`: API smoke test (fold 0, 400 context,
  100 query, 1 estimator, small, CPU): AUC .5224, fit 46.5 s, predict 0.8 s.

Note on the tuning design: fold 4 was the inner validation fold, so the setting
choice has seen fold 4's labels. Folds 0-3 were never scored during tuning.
The summary reports both the 5-fold pooled AUC and the pooled AUC over the
untouched folds 0-3.

### Final 5-fold result (small, 2 estimators, 8,000 context, CPU)

Command (about 18 minutes; 5 folds):
```
HF_HOME=/tmp/hf_kumo /tmp/kumo_env/bin/python scripts/local_kumo_run.py \
    --mode final --fold -1 --device cpu --size small --context 8000 \
    --estimators 2 --batch 500 --threads 3 --tag full_small_c8000_e2
```

| Fold | Rows | Questions | Kumo AUC | Fit / predict s | Simple logistic | One-item | CatBoost d4 |
|---|---|---|---|---|---|---|---|
| 0 | 12,183 | 71 | .6462 | 130.2 / 80.3 | .5341 | .5085 | .6371 |
| 1 | 10,185 | 70 | .6699 | 46.0 / 129.9 | .5092 | .5274 | .6871 |
| 2 | 12,773 | 70 | .6018 | 138.2 / 179.2 | .5202 | .5134 | .6487 |
| 3 | 13,929 | 70 | .6127 | 137.9 / 89.0 | .5418 | .5205 | .6267 |
| 4 (tuning fold) | 11,273 | 70 | .6383 | 45.8 / 108.9 | .5785 | .5262 | .6371 |
| **Pooled** | **60,343** | **351** | **.628295** | | **.536756** | **.518770** | **.643764** |

- Kumo pooled AUC **.628295**, 95% range **[.590, .663]** (1,000 paired bootstrap
  resamples over questions). Pooled over the untouched folds 0-3: **.626307**.
  No out-of-memory failure occurred in the final run (peak RSS 4,522.6 MB).
- Saved S1: pooled .650129, folds .6625, .6906, .6513, .6311, .6450.
  Saved C3: pooled .653661, folds .6560, .6957, .6495, .6329, .6501.
  Saved CatBoost depth 4: pooled .643764, folds .6371, .6871, .6487, .6267, .6371.
  Saved tuned net: .646507. Simple logistic: .536756. One earlier answer: .518770.
- Kumo fold AUCs are lower than S1 on all 5 folds and lower than C3 on all 5
  folds. Against CatBoost depth 4: higher on fold 0 (.6462 vs .6371) and fold 4
  (.6383 vs .6371), lower on folds 1, 2, 3. Against the 6 reference models
  (cat4, net, hist, cat5, S1, C3) on each fold:
  - fold 0: above net, hist, cat4; below cat5, S1, C3.
  - fold 1: below all six.
  - fold 2: below all six.
  - fold 3: below all six.
  - fold 4: above hist, cat5, cat4; below net, S1, C3.
- Against the earlier CPU reference (2,000-row context, small, 2 estimators:
  fold 0 .631, fold 1 .656): 8,000-row context gave .6462 on fold 0 (+.015) and
  .6699 on fold 1 (+.014).
- Reference models recomputed on the same rows, features and folds: script
  `scripts/local_refs_oof.py` (5 workers, exit 0). Attempt 1 finished all 25 S1
  splits and failed at the last step with a script error in the C3 line
  (`sigmoid` was called on the wrong module). Attempt 2 (a restart) reached 24
  of 25 splits and stopped when the computer paused. The line was fixed, a
  resume cache was added, and attempt 3 finished from the saved cache in 689 s.
  Result in
  `out/local_refs_oof.csv` (8 model columns, one per row) and
  `out/local_refs_oof_summary.txt`:
  - one earlier answer .518770; simple logistic .536756; CatBoost depth 4 .643764;
    tuned net .646507; hist GBDT 31 leaves .636390; CatBoost depth 5 (5 seeds)
    .644010; S1 .650129 (folds .6625 .6906 .6513 .6311 .6450); C3 .653661
    (folds .6560 .6957 .6495 .6329 .6501).
  - Every pooled AUC matches the saved value (largest difference 4.8e-07); S1
    and C3 fold AUCs match the Round 8 saved lists (max difference 4.8e-07 and
    4.4e-07); the tuned net from the Round 7 fits and the C3 fits is identical
    (max difference 0.00e+00).
- Paired question bootstrap against the full reference set (1,000 resamples;
  same draws; `--mode combine` re-run, 56 s, exit 0; this replaced the earlier
  summary that had only 3 reference models):
  - Kumo − one earlier answer: **+.1095 [+.071, +.144]** → Kumo clearly higher.
  - Kumo − simple logistic: **+.0915 [+.058, +.126]** → Kumo clearly higher.
  - Kumo − CatBoost depth 4: **−.0155 [−.035, +.001]** → not clearly different.
  - Kumo − tuned net: **−.0182 [−.041, +.000]** → not clearly different.
  - Kumo − hist GBDT: **−.0081 [−.031, +.015]** → not clearly different.
  - Kumo − CatBoost depth 5 (5 seeds): **−.0157 [−.031, −.001]** → reference clearly higher.
  - Kumo − S1: **−.0218 [−.040, −.006]** → S1 clearly higher.
  - Kumo − C3: **−.0254 [−.043, −.010]** → C3 clearly higher.
- Honest rule vs the simple model: Kumo **passes** (AUC .628 > .537 and the
  paired 95% range for AUC(Kumo) − AUC(one earlier answer) is fully above 0).
- Honest rule against the other models: Kumo is not clearly different from
  CatBoost depth 4, the tuned net or the hist GBDT, and it is clearly below
  CatBoost depth 5, S1 and C3. Kumo beats none of them. By point AUC, Kumo
  (.628) is below all of them (.636-.654).
- No claim of a stable bias is made: as in the report, the reliability r stays
  low (.064-.133), and the models gain mostly from question facts.

Saved: `out/local_kumo_full_fold0.json` … `fold4.json`,
`out/local_kumo_full_fold0_pred.csv` … `fold4_pred.csv`,
`out/local_kumo_full_oof.csv` (row_index, fold, question, y, kumo_pred),
`out/local_kumo_full_summary.txt` (full version with 8 reference models),
`out/local_kumo_tuning.jsonl`, `out/local_kumo_smoke_smoke_cpu.json`.
Reference out-of-fold predictions: `out/local_refs_oof.csv`,
`out/local_refs_oof_summary.txt`, `out/local_refs_cheap_summary.txt`.
(Task 4 outputs are listed under Task 4.)

---

## Task 4 — Extra checks

### Raw class data (`scripts/local_raw_class_check.py`)

`out/local_raw_class_check.txt`:

- `data/opaq_70a.csv` (95,735 rows): experiment_type 1 = 67,972, 2 = 27,104,
  3 = 659 rows (no 4 or 5).
- Class rows in the raw file: 659 rows, 3 studies, 7 questions, 259 people:
  - Genschow, 2019: 528 rows, 3 questions, 176 people, true_value present
    (3766, 4708, 4809);
  - Pavlovic, 2022: 72 rows, 3 questions, 24 people, true_value present
    (49, 54, 828);
  - **Dohle, 2021: 59 rows, 1 question ("Probability of a heart attack for a
    vignette"), 59 people, true_value missing in all 59 rows** (anchors 1 and
    90; score and restr_score are NA).
- `out/opaq_clean.csv`: 600 class rows (outlier = 1 in 4), 2 studies, 6
  questions; model rows (people with 2+ scored questions): **596 rows, 6
  questions, 200 people, 2 studies** (same 2 studies as above; Dohle is not in
  the model file because it has no true_value).
- So the expectation is confirmed: only 600 clean class rows from 2 studies,
  and Dohle 2021 has no true_value.

### Fairer label: top third within each anchor group (`scripts/local_anchor_fair_label.py`)

- Idea: the main label (top third of the pull score across all rows of a
  question) gives low-anchor rows a higher positive share than high-anchor rows
  (.375 vs .288, Task 1). The fair label marks the top third of the pull score
  inside each (question, anchor group) separately.
- Rows: the 240 questions from `check_anchor_within_question.py`, only the low
  (anchor_pos < .25) and high (anchor_pos > .75) rows: 44,403 rows (low 22,258,
  high 22,145), 53 feature columns in this subset (same feature recipe,
  rebuilt inside each fold from training rows), 5 folds by question re-shuffled
  inside this set (seed 20261220). Models: simple logistic (ridge 1.0),
  CatBoost depth 4, tuned neural net, nested S1 stack (4 workers), as in Round
  7/8. The build step asserts the main-label values from Task 1 (low .375,
  high .288, low higher 140/240, weighted −.018). Exit 0.
- Saved: `out/local_anchor_fair_label_summary.txt`,
  `out/local_anchor_fair_label_per_question.csv`,
  `out/local_anchor_fair_label_oof.csv` (one row per row, columns: row_index,
  fold, question, anchor_group, y_fair, simple, cat4, net, one, s1). The one
  earlier answer column was added to this file after the run; all AUCs were
  recomputed from the saved file and match the table (.530113, .551927,
  .561547, .558785, .562497).

Label balance (share of rows labelled 1, averaged over the 240 questions):

| Label | low | high | mean diff (low − high) | low higher | sign p | pooled low | pooled high | size-weighted diff |
|---|---|---|---|---|---|---|---|---|
| main label (top third across the question) | .375 | .288 | +.087 | 140/240 | .012 | .321 | .339 | −.018 |
| **fair label (top third inside each group)** | **.335** | **.334** | **+.001** | 104/240 (high higher 110, ties 26) | .73 | .333 | .334 | −.000 |

- Total label-1 rows: fair label 14,811 of 44,403; main label on the same rows
  14,634. The fair label removes the low/high balance gap by construction.

AUC on the fair label (same rows and folds):

| Model | Pooled AUC | Fold AUCs (folds 0–4) |
|---|---|---|
| one earlier answer | .530113 | .5314 .5467 .5103 .5350 .5294 |
| simple logistic (ridge 1.0) | .551927 | .5461 .5704 .5382 .5614 .5456 |
| CatBoost depth 4 | .561547 | .5524 .5863 .5409 .5779 .5528 |
| tuned neural net | .558785 | .5490 .5760 .5417 .5677 .5611 |
| S1 stack (CatBoost + net) | .562497 | .5533 .5858 .5421 .5763 .5580 |

Paired question bootstrap (1,000 resamples over the 240 questions):

- S1 95% range [.549, .577]; S1 − one item +.032 [+.022, +.043] → passes vs
  the simple model.
- S1 − simple logistic +.011 [+.005, +.016] → clearly higher.
- S1 − CatBoost depth 4 +.001 [−.001, +.003] → not clearly different.
- S1 − tuned net +.004 [−.001, +.009] → not clearly different.
- CatBoost 95% range [.548, .575]; CatBoost − one item +.031 [+.021, +.042] →
  passes vs the simple model; CatBoost − S1 −.001 [−.003, +.001].
- Honest rule on the fair label: S1 is not clearly different from CatBoost
  depth 4; S1 passes vs the simple model.
- S1 raw log-odds weights per fold (cat, net): 0: +.757, +.189; 1: +.660,
  +.211; 2: +.704, +.302; 3: +.664, +.251; 4: +.813, +.161.
- Observation: with the fair label all AUCs fall to .53–.56 (S1 .5625 vs .6501
  on the main label). S1 is clearly above the simple logistic model (+.011
  [+.005, +.016]) and one earlier answer, but not clearly above CatBoost depth
  4. The size of the gain over one earlier answer (+.032) is much smaller than
  on the main label (+.131). The main result uses the main label; this is an
  extra check only.

---

## Held-out-studies check for S1 and C3 (24 December 2026)

Script: `scripts/local_holdout_study.py` (5 workers, 709 s, exit 0).
Saved: `out/local_holdout_studies_summary.txt`, `out/local_holdout_studies.csv`
(60,343 rows: row_index, fold, study, question, y, one_train, one_same,
simple, cat4, net, hist, cat5, s1, c3).

Design: same 60,343 rows, `score` column, top-third label, same 57-column
feature recipe (rebuilt inside every split from the training rows only), same
models (simple logistic ridge 1.0; CatBoost depth 4; tuned net 128/600; hist
GBDT 31 leaves; S1 nested weights; C3 = 0.5/0.5 log-odds average of 5-seed
CatBoost depth 5 and the tuned net). Folds: 5 folds by study, 7 of the 35
studies each, greedy balance by rows (rows 12,048 / 12,089 / 11,959 / 12,135 /
12,112; questions 62 / 64 / 71 / 60 / 94); both class studies fell in fold 2.
No study is split across folds. Because a held-out study has new people, the 3
other-answer features are (0, 0, missing=1) for every held-out row (asserted in
all 5 folds): the models use only question and study facts for held-out rows.
Replacing held-out pull ranks with 12345 changed no feature (max shift 0.0).
`one_same` = the person's pull rank on the first of their other questions (by
name) inside the held-out study (0.5 when none); the literal
training-fold-only one-item baseline is 0.5 for all rows here (`one_train`).
Bootstrap: paired, 1,000 resamples, seed 20261220, over questions (fixed rule)
and, extra, over the 35 studies.

| Model | Pooled AUC | 95% range (questions) |
|---|---|---|
| one_train (constant .5) | .500 | — |
| one_same | .526 | [.517, .536] |
| simple logistic | .523 | [.503, .543] |
| CatBoost depth 4 | .583 | [.541, .623] |
| tuned net | .525 | [.493, .559] |
| hist GBDT 31 leaves | .575 | [.534, .613] |
| 5-seed CatBoost depth 5 | .585 | [.543, .626] |
| S1 | .560 | [.520, .597] |
| C3 | .556 | [.521, .594] |

Paired gaps (questions bootstrap):
- S1 − one_same +.034 [−.008, +.075] (includes 0); C3 − one_same +.030
  [−.006, +.069] (includes 0); simple − one_same −.003 [−.027, +.020].
- S1 − simple +.037 [+.005, +.069]; C3 − simple +.033 [−.000, +.069].
- S1 − CatBoost depth 4 −.022 [−.037, −.008]; C3 − CatBoost depth 4 −.026
  [−.048, −.007]; S1 − 5-seed CatBoost depth 5 −.025 [−.041, −.006]; C3 − cat5
  −.029 [−.049, −.008].
- S1 − hist −.014 [−.037, +.010]; C3 − hist −.019 [−.041, +.004]; S1 − C3
  +.004 [−.018, +.027].
- S1 − tuned net +.035 [+.004, +.070]; C3 − tuned net +.031 [+.015, +.049].
- With one_train (.5): S1 +.060 [+.020, +.097]; C3 +.056 [+.021, +.094];
  simple +.023 [+.003, +.043].
- Studies bootstrap (extra): S1 − simple [+.001, +.087]; S1 − cat4 [−.037,
  +.000]; C3 − cat4 [−.053, +.001]; S1 − C3 [−.019, +.035].

Honest rule (one earlier answer = one_same): S1 FAILS vs the simple model (AUC
.560 > .523, but the gap to one earlier answer includes 0); C3 FAILS the same
way. CatBoost depth 4 is clearly higher than S1 and C3 (questions bootstrap).
With the constant .5 baseline (`one_train`), both pass (ranges above 0). S1
raw log-odds weights per fold, cat / net: 0: +.670 / +.029; 1: +.117 / −.038;
2: +.251 / +.066; 3: +.747 / +.101; 4: +.699 / +.011.

Per-fold AUCs (folds 0–4, as in the summary file): S1 .5474 .6993 .6666 .4892
.5344; C3 .5804 .6500 .6172 .4969 .4542; cat4 .5446 .6837 .6583 .4862 .5352;
simple .5176 .5605 .5462 .4751 .5282.
