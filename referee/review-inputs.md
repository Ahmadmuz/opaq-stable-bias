# Referee review inputs (auto-collected)

Report: `out/final_report.md` (sha256 `0e1de91153610095…`)

Files in repo (excl. .git, referee, .github): **165**; files in `out/`: **110**; numeric claims extracted: **695**.

## 1. Headline claim checks

| ID | Claim in report | Evidence file | Status |
|---|---|---|---|
| D1 | raw file has 95,735 answers | `data/opaq_70a.csv` | **PASS** |
| D2 | clean file has 69,034 answers | `out/opaq_clean.csv` | **PASS** |
| D3 | model uses 60,343 person-question rows; 8,522 people; 35 studies; 351 questions | `partb_summary.txt, model_race_summary.txt` | **PASS** |
| D4 | 181 outliers dropped | `partb_summary.txt` | **PASS** |
| D5 | 57 features | `model_race_extra_feat_summary.txt` | **PASS** |
| R1 | average reliability r = .064 (score) | `reliability_summary.txt` | **PASS** |
| R2 | r by score: .064 .098 .133 .078 | `reliability_summary_adjustment.txt` | **PASS** |
| R3 | adjusted reliability .133 | `reliability_summary_adjustment.txt` | **PASS** |
| R4 | restr_score reliability .098 | `reliability_summary_restr_score.txt` | **PASS** |
| R5 | absadjustment reliability .078 | `reliability_summary_absadjustment.txt` | **PASS** |
| R6 | 2,457 question pairs; smallest pair 15 people; 35 studies; 5 uncheckable | `reliability_summary.txt` | **PASS** |
| R7 | only 2 of 35 studies reach .30 (score column) | `reliability_summary.txt` | **PASS** |
| S1 | recovery .768 at 1 question and .882 at 24 questions | `sim_recovery_summary.txt` | **PASS** |
| S2 | zero-bias SD falls from .119 to .034 | `sim_recovery_zero_summary.txt` | **PASS** |
| M1 | simple logistic AUC .537 [.512, .556] | `partb_summary.txt, model_race_summary.txt` | **PASS** |
| M2 | one earlier answer AUC .519; gap +.018 [-.006, +.038] | `partb_summary.txt` | **PASS** |
| M3 | majority guess 66.7% right | `partb_summary.txt` | **PASS** |
| M4 | 14 models tried; 2 pass (squared terms .549, small net .619) | `model_race_summary.txt` | **PASS** |
| M5 | logistic with squared terms AUC .549 [.522, .572] | `model_race_summary.txt` | **PASS** |
| M6 | CatBoost depth 4 AUC .644 [.602, .682]; 9 tree models | `model_race_gbdt_summary.txt` | **PASS** |
| M7 | 3 tree models pass vs the small neural net | `model_race_gbdt_summary.txt` | **PASS** |
| M8 | best tuned net 128/600 AUC .647; 0 of 15 beat CatBoost | `model_race_nn_tune_summary.txt` | **PASS** |
| M9 | tuned net vs CatBoost +.003 [-.012, +.020] | `model_race_nn_tune_summary.txt` | **PASS** |
| M10 | 32 CatBoost settings; 0 of 32 beat depth 4 | `model_race_cat_tune_summary.txt` | **PASS** |
| M11 | extra features do not help (.640 .634 .644 .642 vs .644) | `model_race_extra_feat_summary.txt` | **PASS** |
| M12 | 10 blends tried; 0 of 10 pass vs CatBoost depth 4; C3 .654 | `model_race_blend2_summary.txt` | **PASS** |
| M13 | C3 vs depth 4 +.010 [-.000, +.022] | `model_race_blend2_summary.txt` | **PASS** |
| M14 | S1 AUC .650; vs depth 4 +.006 [+.000, +.015]; 1 of 2 pass | `model_race_stack_summary.txt` | **PASS** |
| T1 | 16 groups (4 scores x 4 subsets incl. all/online/lab/class) | `out/model_race_stack_by_subset.csv` | **PASS** |
| T2 | S1 passes vs the simple model in 12 of 16 groups; C3 in 12 of 16 | `out/model_race_stack_by_subset.csv` | **PASS** |
| T3 | S1 beats CatBoost depth 4 in 2 of 16; C3 in 1 of 16 | `out/model_race_stack_by_subset.csv` | **PASS** |
| T4 | CatBoost is clearly better than S1 in 1 of 16 and than C3 in 2 of 16 | `out/model_race_stack_by_subset.csv` | **PASS** |
| T5 | S1 beats the tuned net in 3 of 16; C3 beats it in 10 of 16; net never better | `out/model_race_stack_by_subset.csv` | **PASS** |
| T6 | C3 has the higher point AUC in 14 of 16 groups; S1 never beats C3 by the rule | `out/model_race_stack_by_subset.csv` | **PASS** |
| T7 | CatBoost depth 4 AUC by score .644 .611 .642 .698; by type online .657 lab .626 class .634 | `model_race_gbdt_by_subset_summary.txt` | **PASS** |
| T7b | CatBoost depth 4 AUC by study type: online .657, lab .626, class .634 | `model_race_gbdt_by_subset_summary.txt` | **PASS** |
| T8 | simple model AUC by score .537 .537 .537 .571; online .535 lab .577 class .671 | `partb_summary.txt` | **PASS** |
| T9 | class is 596 rows, 6 questions, 2 studies | `week3_table.csv` | **PASS** |
| T10 | highest score x type reliability is .159 (adjustment, online) | `week3_by_type.csv` | **PASS** |
| X1 | Kumo pooled AUC .628 [.590, .663]; passes vs simple model | `local_kumo_full_summary.txt` | **PASS** |
| X2 | Kumo does not beat CatBoost (.644): gap -.0155 [-.035, +.001] | `local_kumo_full_summary.txt` | **PASS** |
| X3 | fair label: low anchor top-third .375 vs high .288; low higher in 140 of 240 | `local_anchor_fair_label_summary.txt` | **PASS** |
| X4 | fair label S1 .562 vs main-label S1 .650; S1 passes vs simple, not vs CatBoost | `local_anchor_fair_label_summary.txt` | **PASS** |
| X5 | Round 8 re-run matches saved results exactly (largest difference 0.000e+00) | `local_round8_compare.txt` | **PASS** |
| X6 | raw class rows 659 from 3 studies; Dohle 2021 has no true_value; clean class 600 rows 2 studies | `local_raw_class_check.txt` | **PASS** |
| X7 | held-out-studies check (S1 .560, C3 .556, CatBoost .583; S1/C3 fail vs one_same) | `out/local_holdout_studies_summary.txt` | **PASS** |
| P1 | report cites the 2024 meta-analysis for .126 and treats .30 as a rough benchmark | `out/final_report.md` | **PASS** |

## 2. Cited `out/` files that do not exist

- none

## 3. `out/` files the report never cites

- `out/anchor_within_question.txt`
- `out/check_folds.txt`
- `out/fig_partb.png`
- `out/fig_reliability_absadjustment.png`
- `out/fig_reliability_adjustment.png`
- `out/fig_reliability_restr_score.png`
- `out/fig_week3.png`
- `out/final_report.md`
- `out/kumo_fold0.json`
- `out/kumo_fold1.json`
- `out/kumo_test_c2000_q1000_e2.json`
- `out/kumo_test_smoke.json`
- `out/local_anchor_within_question.csv`
- `out/local_fig_sim_recovery.png`
- `out/local_fig_sim_recovery_zero.png`
- `out/local_kumo_full_fold1.json`
- `out/local_kumo_full_fold1_pred.csv`
- `out/local_kumo_full_fold2.json`
- `out/local_kumo_full_fold2_pred.csv`
- `out/local_kumo_full_fold3.json`
- `out/local_kumo_full_fold3_pred.csv`
- `out/local_kumo_full_fold4.json`
- `out/local_kumo_full_fold4_pred.csv`
- `out/local_kumo_smoke_smoke_cpu.json`
- `out/local_refs_cheap_summary.txt`
- `out/opaq_example_rows.csv`
- `out/opaq_example_sheet.xlsx`
- `out/progress_deck_year7.pptx`
- `out/reliability_pairs.csv`
- `out/reliability_pairs_absadjustment.csv`
- `out/reliability_pairs_adjustment.csv`
- `out/reliability_pairs_restr_score.csv`
- `out/week1_example.md`
- `out/week2_partb.md`
- `out/week3_plan.md`
- `out/week3_summary.md`

## 4. Report decimals not found in any `out/` text file

These are leads for manual checking, not automatic errors (some come from arithmetic or wording).

| Report line | Number | Context |
|---:|---|---|

## 5. Files

The JSON stores the path of all 165 files (`files`), plus `numeric_claim_lines`; the report's numeric claim sentences are re-extracted from `out/final_report.md` on every run.
