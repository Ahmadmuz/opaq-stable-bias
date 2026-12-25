# Final report — Can the published OpAQ designs detect a stable bias at all?

**Name:** muzamel Tokhi  **Date:** 22 December 2026

## The answer

In the simulation, yes: with a strong bias and small noise, the scores find
it (r = .77 with 1 question, .88 with 24). In the real OpAQ data there is no
clear stable bias in people: reliability r is .064 to .133 (all below .30),
the simple model (AUC .537) is not clearly better than one earlier answer,
and the best models (CatBoost .644, tuned neural net .647, and blends at
.648 to .654) gain mostly from facts about the question — which anchor a
person saw, and the task type. So, for people who already have other
answers in the training folds, the designs can predict who is in the top
third on a new question — blends reach .648 to .654, but in the 16
score-by-study-type groups they are not clearly better than CatBoost,
depth 4 in most groups (S1 beats it by my rule in 2 of 16, C3 in 1 of 16).
That edge is much smaller on new studies and new people (S1 .560, C3 .556;
both fail my rule against one earlier answer) and on the fair label that
balances anchor groups (S1 .562). So the designs do not show a strong
stable bias in people.

## Abstract

**Question.** Can the published OpAQ scores detect a stable bias in people?
**Data.** Only the published OpAQ data: 60,343 answers from 8,522 people
in 35 studies. I tested no new people.
**Methods.** I measured how well one answer predicts a person's answer on
another question (reliability r). I ran a simulation with a known bias.
I built models to guess who is in the top third of pull on a new question.
Each new model had to pass a rule fixed before the run.
**Results.** The average reliability is .064, and the average for no
score and no study type reaches .30. The simulation shows that the scores can find a strong
bias (r = .77 to .88). In the real data the simple model (AUC .537) is not
clearly better than one earlier answer (.519). Tree and net models reach
.644 to .647, and blends .648 to .654, but the gain comes mostly from
facts about the question: which anchor the person saw, and the task type.
Under the fixed rule, the stacked blend S1 (.650) is the first model to
pass against the best single model, by a very small margin, in the
all-data score column. On the 4 scores and 3 study types (16 groups), S1
beats CatBoost, depth 4 by the rule in 2 groups and the fixed 50/50 blend
C3 beats it in 1; C3 has the higher point AUC in 14 of 16 groups.
**Conclusion.** For known people on a new question, the OpAQ designs
predict who is in the top third of pull (blends .648 to .654), but mostly
from facts about the question. The edge is much smaller on new studies and
new people (S1 .560; it fails the rule against one earlier answer) and on
the fair label (S1 .562). The designs do not show a strong stable bias in
people.

## What I used

- OpAQ data (Röseler et al., 2022; data set: Röseler, Weber, & Schütz,
  2021). It is free to use (CC BY 4.0).
  **I did not test any people.**
- 95,735 answers in the full set. I kept 69,034 after removing answers with
  no anchor (4,280), no true value (20,539), no answer (767) or anchor =
  true value (1,115). The model uses 60,343 person-question rows from 8,522
  people, 35 studies and 351 questions (181 outliers dropped; people with 2
  or more scored questions).
- **Anchor:** the starting number the question shows. **True value:** the
  correct answer. **Estimate:** the person's answer.
- **The 4 scores:** `score` = (estimate − anchor) / (true − anchor);
  `adjustment` = estimate − anchor; `absadjustment` = |estimate − anchor|;
  `restr_score` = `score` cut to stay between 0 and 1.
- **Pull:** how far an answer moved from the true value toward the anchor
  (0 = stayed on the true value, 1 = on the anchor). **Top third:** the 1 in
  3 people with the largest pull on that question. This is the label the
  model tries to guess.
- **57 features:** facts about the question (where the anchor sits among the
  question's anchors, the gap to the true value, and 10 study-detail columns
  such as task type and scale) and the person's other answers (their average
  pull rank on other questions, how many, and a flag). Never the answer
  being guessed.
- 3 study types have rows: online, lab and class. Field and mixed have no
  rows in the data.
- **AUC:** a score from 0 to 1 (Hanley & McNeil, 1982). .50 is a coin toss.
  1.00 is always right. I hoped for about .55. .60 or more would be a strong
  result.
- **95% range:** 1,000 bootstrap resamples over questions (Efron, 1979).
  The same resamples for two models give a paired range for the gap. If the
  range includes 0, the two are not clearly different.
- **r:** a correlation from −1 to 1. It says how well a person's answer on
  one question predicts their answer on another. .30 is the rough line for
  "reliable" used in this project (a rule of thumb; see the note on the
  references). The published average is .126 (Röseler et al., 2024).

## Day 1 — the reliability check

**Figure 1 — reliability r by study (Day 1)**

![Inter-question reliability by study](fig_reliability.png)

If I know how a person answered one question, can I guess their answer on
another? I kept the 35 studies that have two or more questions and at least
one question pair with 10 or more shared people (2,457 question pairs; the
smallest pair has 15 people). The average r is **.064**. The published
average is .126 (Röseler et al., 2024). Only 2 of 35 studies reach .30 on
`score` (the other scores: 4 of 35 for `restr_score`, 6 of 35 for
`adjustment`, 1 of 35 for `absadjustment`). Five studies could not be
checked because no person answered both questions.

## Test 1 — the simulation (Day 2)

**Figure 2 — recovery by number of questions (Test 1)**

![Simulation recovery](fig_sim_recovery.png)

**Prediction:** recovery stays near zero, even with 24 questions per person.
**What would change my mind:** recovery climbing clearly with more questions.

**What happened:** each pretend person got 1, 3, 6, 12 or 24 questions from
one study. I put in a strong bias and small noise. With 1 question per
person, recovery was **.77**; with 24 questions, **.88**. All 4 scores gave
the same numbers. In the zero-bias control, the spread (SD) of the measured
pull across people fell from .119 with 1 question to .034 with 24.

**My prediction was wrong.** The reason is the pretend test: the bias is
strong and the noise is small, so the scores can find it. This does not show
that real people are consistent.

## Test 2 — the model (Day 2)

**Figure 3 — 23 models on the same rows and folds (Test 2)**

![Model comparison](fig_model_race.png)

**Prediction:** AUC about .55 on new questions. **What would change my
mind:** AUC clearly above .60.

**The simple model:** logistic regression (ridge 1.0), 5 folds by question.
AUC **.537** [.512, .556]. The biggest-group guess gets 66.7% right, but its
AUC is .500. One earlier answer alone gives .519. The gap is +.018
[−.006, +.038] — it includes zero, so the model is **not clearly better**
than one earlier answer.

**Round 1 — the 14-model check.** I tried 14 models on the same rows,
features and folds: logistic regression (6 versions), a least-squares line,
linear discriminant analysis, Gaussian naive Bayes, a decision stump,
bagged stumps, boosted stumps, 1-D k-nearest neighbours and a small neural
net. Two more rows are the baselines: the biggest group and one earlier
answer. Rule, fixed before the runs: a new model can replace the simple
model only if it beats .537 and its paired 95% range for AUC(new) − AUC(one
earlier answer) is fully above zero. I report all 14. Two of the 14 passed:

- logistic regression with squared terms: AUC .549 [.522, .572], +.030
  [+.005, +.053] over one earlier answer;
- **small neural net** (1 hidden layer, 8 units): AUC .619 [.576, .660],
  +.101 [+.057, +.142] over one earlier answer.

**Round 2 — gradient boosted trees.** A gradient boosted tree builds many
small decision trees one after another; each new tree fixes the mistakes of
the trees before it. I tried 9 tree models on the same rows, features and
folds: 4 histogram tree models from scikit-learn (Pedregosa et al., 2011),
4 CatBoost models (CatBoost is a tree program; Prokhorenkova et al.,
2018), and 1 classic tree model from scikit-learn.
The 9 settings were fixed before the runs; I did not tune on the test folds.
Rule for this round: the same rule against the simple model, and a second
rule against the new best model — a tree model replaces the small neural
net only if its AUC is higher and the paired 95% range for AUC(tree) −
AUC(neural net) is fully above zero. I report all 9:

| Model | AUC [95% range] | vs one earlier answer | vs neural net (.619) | Rule |
|---|---:|---:|---:|---|
| CatBoost, depth 4 | **.644** [.602, .682] | +.125 [+.084, +.163] | +.024 [+.005, +.044] | passes both |
| CatBoost, depth 6 | .642 [.599, .680] | +.123 [+.080, +.162] | +.022 [+.003, +.040] | passes both |
| CatBoost, depth 4, slow | .640 [.596, .678] | +.121 [+.079, +.160] | +.020 [+.001, +.038] | passes both |
| hist GBDT, 31 leaves | .636 [.601, .672] | +.118 [+.080, +.154] | +.017 [−.006, +.040] | vs simple model only |
| hist GBDT, 15 leaves | .633 [.595, .669] | +.115 [+.076, +.151] | +.014 [−.007, +.035] | vs simple model only |
| CatBoost, depth 3 | .633 [.589, .671] | +.114 [+.071, +.153] | +.014 [−.006, +.035] | vs simple model only |
| hist GBDT, 15 leaves, slow | .632 [.595, .667] | +.114 [+.075, +.150] | +.013 [−.008, +.034] | vs simple model only |
| hist GBDT, 7 leaves | .625 [.584, .661] | +.106 [+.066, +.144] | +.005 [−.016, +.028] | vs simple model only |
| classic GBDT, depth 3 | .622 [.579, .659] | +.104 [+.062, +.143] | +.003 [−.022, +.029] | vs simple model only |

All 9 tree models pass the rule against the simple model. Three CatBoost
models also pass against the small neural net. **New best model: CatBoost,
depth 4, AUC .644 [.602, .682].** Two other tree programs (LightGBM and
XGBoost) need a system library that is missing on this Mac, so they were
not run.

**Round 3 — tuning the neural net.** The net in round 1 was not tuned (8
hidden units, 120 training steps). I tried 15 settings on the same rows,
features and folds: hidden units 8, 16, 32, 64 or 128 × training steps 120,
300 or 600. All other settings stayed the same (1 hidden layer, lr .01,
weight decay 1e-3). Rule for this round: the same rule against the simple
model, and — as in the tree round — a setting replaces CatBoost only if its
AUC is higher and the paired 95% range for AUC(setting) − AUC(CatBoost) is
fully above zero. I report all 15:

| Hidden units | Steps | AUC [95% range] | vs one earlier answer | vs CatBoost (.644) | Rule |
|---:|---:|---:|---:|---:|---|
| 8 | 120 | .619 [.576, .660] | +.101 [+.057, +.142] | −.024 [−.044, −.005] | vs simple model only |
| 8 | 300 | .628 [.586, .665] | +.109 [+.069, +.145] | −.016 [−.041, +.008] | vs simple model only |
| 8 | 600 | .635 [.595, .671] | +.116 [+.078, +.150] | −.009 [−.033, +.015] | vs simple model only |
| 16 | 120 | .623 [.579, .662] | +.104 [+.062, +.143] | −.021 [−.043, −.001] | vs simple model only |
| 16 | 300 | .634 [.597, .670] | +.116 [+.078, +.152] | −.009 [−.023, +.005] | vs simple model only |
| 16 | 600 | .638 [.602, .672] | +.119 [+.082, +.155] | −.006 [−.024, +.015] | vs simple model only |
| 32 | 120 | .630 [.589, .667] | +.111 [+.069, +.152] | −.014 [−.031, +.003] | vs simple model only |
| 32 | 300 | .640 [.604, .675] | +.122 [+.084, +.158] | −.003 [−.017, +.011] | vs simple model only |
| 32 | 600 | .645 [.608, .679] | +.127 [+.089, +.161] | +.002 [−.015, +.018] | vs simple model only |
| 64 | 120 | .631 [.589, .667] | +.112 [+.070, +.150] | −.013 [−.028, +.002] | vs simple model only |
| 64 | 300 | .635 [.596, .670] | +.116 [+.077, +.152] | −.009 [−.027, +.007] | vs simple model only |
| 64 | 600 | .636 [.598, .670] | +.118 [+.079, +.153] | −.007 [−.026, +.009] | vs simple model only |
| 128 | 120 | .631 [.587, .669] | +.112 [+.068, +.151] | −.013 [−.028, +.001] | vs simple model only |
| 128 | 300 | .640 [.602, .674] | +.121 [+.083, +.156] | −.004 [−.019, +.012] | vs simple model only |
| 128 | 600 | **.647** [.611, .681] | +.128 [+.090, +.163] | +.003 [−.012, +.020] | vs simple model only |

All 15 settings pass the rule against the simple model; their AUC runs
from .619 to .647, and each beats one earlier answer by +.101 to +.128.
More training steps helped at every net size. More hidden units helped
less: at 300 and 600 steps, 64 units scored a little lower than 32 or 128.
**None of the 15 beats CatBoost by the rule.** The best setting is 128
hidden units, 600 steps: AUC .647 [.611, .681], +.003 [−.012, +.020] vs
CatBoost (.644); the next is 32 units, 600 steps: .645 [.608, .679],
+.002 [−.015, +.018]. So the tuned net catches up with CatBoost (+.027 over
the untuned net) but does not clearly pass it. **CatBoost, depth 4 (AUC
.644) stays the best model by the rule.** The full table is also in
`out/model_race_nn_tune.csv` and `out/model_race_nn_tune_summary.txt`.
On the 4 scores and 3 study types (16 groups; Test 3), the tuned net passes
the simple-model rule in 12 of 16 groups, but it beats CatBoost in 0 of 16:
CatBoost is clearly better in 3 lab cells, and the other 13 groups are not
clearly different.

**Round 4 — tuning CatBoost.** CatBoost, depth 4, was the best model of
round 2. I tried 32 more CatBoost settings on the same rows, features and
folds: depth 3 to 8, 300 to 1500 trees, learning rate .02 to .05, L2
penalty 3 to 10, random strength, row subsampling, column subsampling,
one-hot handling, Plain boosting and Lossguide trees. The 32 settings were
fixed before the runs. Rule for this round: the same rule against the
simple model, and a setting replaces CatBoost, depth 4 only if its AUC is
higher and the paired 95% range for AUC(setting) − AUC(CatBoost, depth 4)
is fully above zero. I report all 32 (also in `out/model_race_cat_tune.csv`
and `out/model_race_cat_tune_summary.txt`):

| Setting | AUC | vs depth 4 (.644) [95% range] |
|---|---:|---:|
| d3, 300 trees, lr .05 | .633 | −.011 [−.017, −.004] |
| d3, 600 trees, lr .05 | .638 | −.006 [−.011, −.001] |
| d4, 600 trees, lr .05 | .642 | −.002 [−.008, +.004] |
| d4, 900 trees, lr .03 | .641 | −.003 [−.011, +.004] |
| d4, 1500 trees, lr .02 | .639 | −.005 [−.015, +.002] |
| d5, 300 trees, lr .05 | .644 | −.000 [−.010, +.008] |
| d5, 600 trees, lr .05 | .638 | −.006 [−.021, +.005] |
| d5, 900 trees, lr .03 | .643 | −.001 [−.011, +.009] |
| d5, 1500 trees, lr .02 | .640 | −.004 [−.015, +.005] |
| d6, 300 trees, lr .05 | .642 | −.002 [−.017, +.010] |
| d6, 600 trees, lr .03 | .641 | −.003 [−.019, +.009] |
| d6, 900 trees, lr .03 | .638 | −.005 [−.021, +.007] |
| d6, 1500 trees, lr .02 | .636 | −.008 [−.026, +.005] |
| d7, 300 trees, lr .05 | .637 | −.007 [−.026, +.007] |
| d7, 600 trees, lr .03 | .641 | −.002 [−.017, +.009] |
| d8, 300 trees, lr .05 | .643 | −.001 [−.017, +.012] |
| d8, 600 trees, lr .03 | .642 | −.002 [−.019, +.011] |
| d6, 600 trees, lr .03, l2 6 | .641 | −.003 [−.015, +.007] |
| d6, 600 trees, lr .03, l2 10 | .641 | −.003 [−.018, +.008] |
| d6, 600 trees, lr .03, random_strength 2 | .642 | −.001 [−.020, +.013] |
| d6, 600 trees, lr .03, random_strength 4 | .639 | −.005 [−.025, +.010] |
| d6, 600 trees, lr .03, subsample .7 | .643 | −.001 [−.013, +.009] |
| d6, 600 trees, lr .03, subsample .9 | .639 | −.005 [−.023, +.009] |
| d6, 600 trees, lr .03, rsm .7 | .642 | −.002 [−.015, +.009] |
| d6, 600 trees, lr .03, rsm .85 | .639 | −.004 [−.018, +.007] |
| d4, 600 trees, lr .05, l2 10 | .637 | −.007 [−.017, +.001] |
| d4, 600 trees, lr .05, subsample .8 | .641 | −.003 [−.014, +.005] |
| d6, 600 trees, lr .03, one_hot 255 | .641 | −.003 [−.019, +.009] |
| d6, 600 trees, lr .03, Plain boosting | .641 | −.003 [−.019, +.009] |
| d6, 600 trees, lr .03, Lossguide 32 leaves | .636 | −.008 [−.023, +.003] |
| d6, 600 trees, lr .03, Bayesian .8 | .641 | −.003 [−.018, +.010] |
| d5, 600 trees, lr .05, subsample .8, rsm .7 | .643 | −.001 [−.013, +.011] |

All 32 settings pass the rule against the simple model (+.114 to +.125 over
one earlier answer); their AUC runs from .633 to .644. **None of the 32
beats CatBoost, depth 4 by the rule.** The best setting is depth 5, 300
trees, lr .05: AUC .644 [.602, .682], gap −.000 [−.010, +.008] vs depth 4
(the exact gap is −0.00004). Next are depth 8, 300 trees (.643) and depth
5, 900 trees, lr .03 (.643). Tuning does not move the ceiling: it stays
flat near .644. The 32 settings were compared on the same 5 folds, so the
best of them can look a little better by chance.

**Extra features.** I also tried 4 leak-free feature groups on CatBoost,
depth 4: (A) the anchor value, absolute gap and unsigned relative gap;
(B) question size facts (single-anchor flag, number of anchors, number of
people); (C) the share of the person's other training questions in the top
third; (D) all three together. None helped: AUC .640, .634, .644 and .642
vs .644 with the 57 features (`out/model_race_extra_feat_summary.txt`), so
the 57 features stay unchanged.

**Rounds 5–6 — seeds and blends.** To test whether the best tree model and
the tuned net add up, I tried 10 simple combinations on the same rows and
folds, fixed before the runs and all reported: a 5-seed average of CatBoost,
depth 5; probability and rank averages of CatBoost, depth 5, and the tuned
net; probability averages with weights 0.6/0.4 and 0.4/0.6; log-odds
averages 0.5/0.5 and 0.4/0.6; and three-model averages that add the simple
logistic model or the round-2 hist GBDT (31 leaves). Rule: same as before —
a blend replaces CatBoost, depth 4 only if its AUC is higher and the paired
95% range for AUC(blend) − AUC(CatBoost, depth 4) is fully above zero. I
report all 10 (also in `out/model_race_blend.csv`, `out/model_race_blend2.csv`
and their summaries):

| Blend | AUC [95% range] | vs depth 4 (.644) [95% range] | vs tuned net (.647) [95% range] | Rule |
|---|---:|---:|---:|---|
| B1 5-seed CatBoost, depth 5 | .644 [.601, .683] | +.000 [−.008, +.007] | −.002 [−.020, +.013] | vs simple only |
| B2 prob. average, CatBoost depth 5 + tuned net | .653 [.615, .688] | +.010 [−.001, +.022] | +.007 [−.001, +.014] | vs simple only |
| B3 rank average, CatBoost depth 5 + tuned net | .652 [.613, .687] | +.008 [−.001, +.020] | +.006 [−.003, +.014] | vs simple only |
| B4 prob. average, 5-seed CatBoost depth 5 + tuned net | .654 [.615, .689] | +.010 [−.001, +.022] | +.007 [−.000, +.014] | vs simple only |
| C1 prob. 0.6 CatBoost (5 seeds) + 0.4 net | .654 [.615, .689] | +.010 [−.000, +.021] | +.007 [−.002, +.016] | vs simple only |
| C2 prob. 0.4 CatBoost (5 seeds) + 0.6 net | .653 [.615, .688] | +.009 [−.002, +.023] | +.007 [+.001, +.012] | vs simple and tuned net, not depth 4 |
| C3 log-odds 0.5 CatBoost (5 seeds) + 0.5 net | .654 [.615, .689] | +.010 [−.000, +.022] | +.007 [−.000, +.014] | vs simple only |
| C4 log-odds 0.4 CatBoost (5 seeds) + 0.6 net | .653 [.615, .688] | +.009 [−.002, +.023] | +.007 [+.001, +.012] | vs simple and tuned net, not depth 4 |
| C5 average, CatBoost + net + simple logistic | .651 [.613, .685] | +.007 [−.003, +.019] | +.005 [−.002, +.012] | vs simple only |
| C6 average, CatBoost + net + hist GBDT 31 leaves | .653 [.615, .688] | +.009 [−.001, +.022] | +.006 [−.002, +.015] | vs simple only |

All 10 blends beat one earlier answer by +.125 to +.135. A 5-seed average of
CatBoost alone gives no gain (.644). The best point AUC is the log-odds
average C3: .654 [.615, .689], +.010 [−.000, +.022] vs CatBoost, depth 4
(the exact lower end is −0.0004, just below 0) and +.007 [−.000, +.014] vs
the tuned net. **No blend beats CatBoost, depth 4 by the rule** (0 of 10).
Two blends that put 0.6 weight on the net (C2 and C4) pass the rule against
the tuned net, but not against CatBoost, depth 4. So the point AUC rises
from .644 to .654, but not clearly: **CatBoost, depth 4 stays the best model
by the rule at this point** (round 7 below changes this). The 10 blends were
tried after rounds 3–4, so their ranges are a guide.

**Round 7 — a small stacked blend.** A stack learns how much weight to give
each base model. To keep the test folds out of that choice, I used a nested
split by question: for each outer fold, the base models guessed the 4
training folds through inner splits (fit on 3 folds, guess the 4th), and the
weights were fitted on those inner guesses only. The features were rebuilt
inside every split. The weights are a logistic model on the base models'
log-odds (ridge 1.0) with an intercept. Base models: CatBoost, depth 4; the
tuned net (128 units, 600 steps); and hist GBDT (31 leaves). I tried 2
stacks, fixed before the run (also in `out/model_race_stack.csv` and
`out/model_race_stack_summary.txt`):

| Stack | AUC [95% range] | vs depth 4 (.644) [95% range] | vs tuned net (.647) [95% range] | Rule |
|---|---:|---:|---:|---|
| S1 CatBoost depth 4 + tuned net | .650 [.610, .687] | +.006 [+.000, +.015] | +.004 [−.007, +.014] | passes vs simple model and depth 4; not vs tuned net |
| S2 CatBoost depth 4 + tuned net + hist GBDT 31 leaves | .648 [.609, .685] | +.004 [−.003, +.014] | +.002 [−.008, +.012] | vs simple model only |

Both stacks beat one earlier answer (+.131 [+.090, +.171] for S1, +.129
[+.088, +.167] for S2). The learned weights mostly favour CatBoost: the
mean raw log-odds weight is +0.68 for CatBoost and +0.16 for the tuned net
(S2: +0.46 CatBoost, +0.13 net, +0.22 hist GBDT). **S1 passes the rule
against CatBoost, depth 4**: its AUC is higher and the 95% range for the
gap, +.006 [+.000, +.015], is fully above zero. But the lower end is only
+0.0001, so the pass is on a knife edge, and S1 does not clearly beat the
tuned net (+.004 [−.007, +.014]). S2 does not pass. By the fixed rule, S1
(AUC .650) was the new best model by the rule after round 7 — the first
model to pass against the best single model — with two cautions: the margin is tiny, and
the base models were chosen in earlier rounds on the same folds (the nested
split removes the blend-weight fitting only). The best point AUC is still
the log-odds blend C3 (.654), which did not pass the rule against CatBoost,
depth 4. The 16-group check is in Round 8, under Test 3.

**Why did the models go higher?** Extra checks on the same rows and folds,
for the small neural net (8 units), CatBoost, depth 4, and the best tuned
net (128 units, 600 steps):

- other answers only (the person's pull rank on their other questions):
  AUC .532 (net 8), .525 (CatBoost), .533 (tuned net) — almost nothing;
- question facts only: AUC .589 (net 8), .623 (CatBoost), .621 (tuned net);
- without the anchor position: .593 (net 8), .636 (CatBoost), .609 (tuned
  net);
- question-type dummies only: .503 (net); dummies + the anchor position:
  .601 (CatBoost); dummies + the gap to the true value: .625 (CatBoost);
- a logistic model with anchor-position × study-detail terms: .583;
- in the 240 questions that used both a low and a high anchor, people who
  saw the low anchor were in the top third 37.5% of the time, and people
  who saw the high anchor 28.8% (mean over the 240 questions). The low
  group has the higher share in 140 of the 240 questions, the high group in
  100. For preference questions it is 20 of 20 (low .663 vs high .011); for
  lightness questions it is 0 of 3 (low .016 vs high .737).

So all three models gain mostly from **facts about the question** (which
anchor the person saw, the gap to the true value, and the study details such
as task type and scale), not from a stable bias in the person.

**Does the best model hold in other groups?** I ran CatBoost, depth 4, on
the 4 scores and the 3 study types (Test 3, Figure 4). It passes the rule
against the simple model in **12 of 16 groups** (all groups outside class).
It also beats the small neural net by the paired rule in **9 of 16 groups**.
In class it fails the rule: the simple model is higher in all 4 class cells.
By my own "AUC above .60" line, the tree model is a strong result — I
changed my mind about the simple model. But the gain comes mostly from
question facts, not from a stable bias in the person.

## Test 3 — does the answer stay the same? (Day 3)

**Figure 4 — AUC by score and study type for both models (Test 3)**

![AUC by score and study type](fig_gbdt_by_subset.png)

**Prediction:** the answer stays the same for all 4 scores and each study
type. **What would change my mind:** AUC ≥ .60 or r ≥ .30 in a group that is
not tiny.

**For the simple model:**

- AUC by score (all data): .537, .537, .537 and .571. All below .60.
- AUC by study type (score column): online .535, lab .577, class .671.
- Outside class, only lab with `absadjustment` reaches .60: .612
  [.548, .676]. Its range starts below .60.
- Reliability r by score: .064, .098, .133 and .078. All below .30;
  `adjustment` is just above the published .126. By study type (score
  column): .067 online, .025 lab, .134 class. All 12 score × type values
  stay below .30 (the highest is online with `adjustment`: .159).

**For CatBoost, depth 4 (best single model):**

- AUC by score (all data): .644 (`score`), .611 (`restr_score`), .642
  (`adjustment`) and .698 (`absadjustment`). All 4 pass the rule against the
  simple model, and all 4 beat the neural net by the paired rule (+.017 to
  +.024).
- AUC by study type (score column): online .657, lab .626, class .634.
  Online and lab pass the rule for all 4 scores (.604 to .716). Class fails
  the rule in all 4 cells: CatBoost gets .624 to .634, the simple model .646
  to .671, and the gap to one earlier answer includes 0. Class is small (596
  rows, 6 questions, 2 studies) — treat it as tentative.
- Against the untuned neural net (8 units, 120 steps): CatBoost wins by the
  paired rule in 9 of 16 groups (all 4 scores on all data, online with
  `score`, `restr_score` and `adjustment`, lab with `score` and
  `adjustment`). The untuned net is not clearly behind in the other 7 (for
  example online with `absadjustment`: .716 vs .704, gap +.012 [−.006,
  +.031]).

**For the tuned neural net (128 units, 600 steps):** it passes the rule
against the simple model in 12 of 16 groups (it fails only in class, where
it gets .574 to .636 and the gap to one earlier answer includes 0). Against
CatBoost, depth 4, it passes the rule in **0 of 16 groups**: CatBoost is
clearly better in 3 lab cells, and the other 13 groups are not clearly
different (the gap range includes 0). All 16 groups:

| Subset | Score | Tuned net AUC [95% range] | CatBoost | vs CatBoost [95% range] | vs one earlier answer | Rule |
|---|---|---:|---:|---:|---:|---|
| all | score | .647 [.611, .681] | .644 | +.003 [−.012, +.020] | +.128 [+.090, +.163] | passes vs simple; n.s. vs CatBoost |
| all | restr_score | .611 [.581, .636] | .611 | +.001 [−.016, +.018] | +.087 [+.058, +.112] | passes vs simple; n.s. vs CatBoost |
| all | adjustment | .646 [.610, .681] | .642 | +.004 [−.011, +.021] | +.128 [+.089, +.163] | passes vs simple; n.s. vs CatBoost |
| all | absadjustment | .691 [.660, .722] | .698 | −.006 [−.018, +.006] | +.147 [+.112, +.182] | passes vs simple; n.s. vs CatBoost |
| online | score | .643 [.586, .696] | .657 | −.014 [−.035, +.008] | +.127 [+.075, +.176] | passes vs simple; n.s. vs CatBoost |
| online | restr_score | .609 [.566, .648] | .620 | −.011 [−.027, +.005] | +.088 [+.050, +.121] | passes vs simple; n.s. vs CatBoost |
| online | adjustment | .643 [.586, .696] | .658 | −.015 [−.036, +.006] | +.127 [+.075, +.176] | passes vs simple; n.s. vs CatBoost |
| online | absadjustment | .714 [.674, .748] | .716 | −.002 [−.020, +.014] | +.179 [+.135, +.221] | passes vs simple; n.s. vs CatBoost |
| lab | score | .591 [.549, .623] | .626 | −.035 [−.084, −.005] | +.057 [+.016, +.094] | passes vs simple; CatBoost better |
| lab | restr_score | .596 [.565, .625] | .604 | −.007 [−.029, +.012] | +.065 [+.033, +.098] | passes vs simple; n.s. vs CatBoost |
| lab | adjustment | .591 [.549, .623] | .626 | −.035 [−.084, −.005] | +.057 [+.016, +.094] | passes vs simple; CatBoost better |
| lab | absadjustment | .625 [.592, .659] | .653 | −.028 [−.052, −.001] | +.046 [+.012, +.082] | passes vs simple; CatBoost better |
| class | score | .574 [.462, .666] | .634 | −.060 [−.197, +.050] | −.047 [−.206, +.048] | fails vs simple; n.s. vs CatBoost |
| class | restr_score | .624 [.557, .688] | .627 | −.004 [−.043, +.035] | +.004 [−.074, +.051] | fails vs simple; n.s. vs CatBoost |
| class | adjustment | .574 [.462, .666] | .634 | −.060 [−.197, +.050] | −.047 [−.206, +.048] | fails vs simple; n.s. vs CatBoost |
| class | absadjustment | .636 [.581, .743] | .624 | +.011 [−.020, +.048] | +.030 [−.006, +.104] | fails vs simple; n.s. vs CatBoost |

**Round 8 — S1 and C3 on the 4 scores and 3 study types.** Round 7 chose
the stacked blend S1 (.650) as the best model by the rule, by a very small
margin, and said it still needed the 16-group check. This round runs S1,
the C3 blend (log-odds average with fixed 0.5/0.5 weights; the best point
AUC at .654), CatBoost, depth 4, and the tuned net in the same 16 groups,
with the same rule fixed before the run. Each group has its own 5-fold
split by question. S1's weights are learned inside each group, on inner
splits of that group's training folds only (same nested method as round
7). C3 has fixed weights, so nothing is learned. Every model is trained
inside each group. All numbers are in `out/model_race_stack_by_subset.csv`
and `out/model_race_stack_by_subset_summary.txt`. The all × score row
repeats the round 7 numbers exactly, and CatBoost, the tuned net, the
simple model and the one-item baseline match the earlier group tables in
all 16 groups.

**S1 in the 16 groups.** The columns show the gap vs a model; a negative
gap means S1 is lower. In the Rule column, "passes vs simple" is the rule
against the simple model; "beats X" means a higher AUC and a paired 95%
range for the gap fully above 0; "X better" means the range is fully below
0; n.s. means the range includes 0.

| Subset | Score | S1 AUC [95% range] | vs CatBoost, depth 4 | vs tuned net | vs C3 | Rule |
|---|---:|---:|---:|---:|---:|---|
| all | score | .650 [.610, .687] | +.006 [+.000, +.015] | +.004 [−.007, +.014] | −.004 [−.009, +.002] | passes vs simple; beats CatBoost; n.s. vs net; n.s. vs C3 |
| all | restr_score | .616 [.582, .644] | +.005 [−.003, +.013] | +.004 [−.007, +.015] | −.004 [−.009, +.001] | passes vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| all | adjustment | .647 [.605, .684] | +.005 [−.001, +.012] | +.001 [−.011, +.012] | −.006 [−.013, −.001] | passes vs simple; n.s. vs CatBoost; n.s. vs net; C3 better |
| all | absadjustment | .699 [.669, .728] | +.001 [−.002, +.005] | +.008 [−.002, +.017] | −.001 [−.007, +.004] | passes vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| online | score | .654 [.598, .702] | −.002 [−.014, +.011] | +.011 [−.009, +.032] | −.005 [−.019, +.008] | passes vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| online | restr_score | .620 [.575, .657] | +.000 [−.004, +.005] | +.011 [−.003, +.024] | −.001 [−.008, +.006] | passes vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| online | adjustment | .657 [.599, .707] | −.001 [−.011, +.010] | +.013 [−.005, +.034] | −.002 [−.015, +.008] | passes vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| online | absadjustment | .724 [.689, .754] | +.008 [+.001, +.016] | +.010 [+.000, +.022] | −.001 [−.007, +.004] | passes vs simple; beats CatBoost; beats net; n.s. vs C3 |
| lab | score | .620 [.591, .650] | −.006 [−.014, +.000] | +.029 [+.003, +.071] | +.010 [−.002, +.033] | passes vs simple; n.s. vs CatBoost; beats net; n.s. vs C3 |
| lab | restr_score | .604 [.570, .636] | +.000 [−.010, +.011] | +.007 [−.004, +.021] | −.003 [−.008, +.001] | passes vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| lab | adjustment | .620 [.591, .650] | −.006 [−.014, +.000] | +.029 [+.003, +.071] | +.010 [−.002, +.033] | passes vs simple; n.s. vs CatBoost; beats net; n.s. vs C3 |
| lab | absadjustment | .638 [.604, .673] | −.015 [−.025, −.003] | +.013 [−.009, +.034] | −.011 [−.020, −.001] | passes vs simple; CatBoost better; n.s. vs net; C3 better |
| class | score | .590 [.403, .682] | −.044 [−.189, +.017] | +.016 [−.206, +.181] | −.034 [−.229, +.061] | fails vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| class | restr_score | .544 [.491, .618] | −.083 [−.162, +.007] | −.080 [−.170, +.026] | −.092 [−.172, +.003] | fails vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| class | adjustment | .590 [.403, .682] | −.044 [−.189, +.017] | +.016 [−.206, +.181] | −.034 [−.229, +.061] | fails vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |
| class | absadjustment | .606 [.583, .702] | −.018 [−.061, +.027] | −.029 [−.062, +.011] | −.030 [−.086, +.025] | fails vs simple; n.s. vs CatBoost; n.s. vs net; n.s. vs C3 |

Both blends pass the rule against the simple model in **12 of 16 groups**:
they fail in the 4 class cells, as CatBoost and the tuned net do. S1
passes the rule against CatBoost, depth 4 in **2 of 16 groups**: all ×
score (+.006 [+.000, +.015]) and online × absadjustment (+.008 [+.001,
+.016]). CatBoost is clearly better in 1 group (lab × absadjustment:
−.015 [−.025, −.003]); in the other 13 groups S1 and CatBoost are **not
clearly different**. S1 beats the tuned net by the rule in 3 groups
(online × absadjustment, lab × score, lab × adjustment), and the net is
never clearly better. Against C3, S1 never wins by the rule (0 of 16), and
C3 is clearly better in 2 groups (all × adjustment, lab × absadjustment);
in 14 groups the two blends are not clearly different.

**C3 in the 16 groups** (same rule):

| Subset | Score | C3 AUC [95% range] | vs CatBoost, depth 4 | vs tuned net | Rule |
|---|---:|---:|---:|---:|---|
| all | score | .654 [.615, .689] | +.010 [−.000, +.022] | +.007 [−.000, +.014] | passes vs simple; n.s. vs CatBoost; n.s. vs net |
| all | restr_score | .619 [.588, .646] | +.008 [−.002, +.018] | +.008 [+.001, +.015] | passes vs simple; n.s. vs CatBoost; beats net |
| all | adjustment | .653 [.615, .688] | +.011 [+.001, +.022] | +.007 [−.000, +.014] | passes vs simple; beats CatBoost; n.s. vs net |
| all | absadjustment | .700 [.669, .729] | +.003 [−.005, +.012] | +.009 [+.005, +.014] | passes vs simple; n.s. vs CatBoost; beats net |
| online | score | .660 [.601, .712] | +.003 [−.008, +.015] | +.016 [+.005, +.030] | passes vs simple; n.s. vs CatBoost; beats net |
| online | restr_score | .621 [.578, .660] | +.001 [−.009, +.011] | +.012 [+.005, +.020] | passes vs simple; n.s. vs CatBoost; beats net |
| online | adjustment | .659 [.600, .711] | +.001 [−.010, +.013] | +.016 [+.004, +.029] | passes vs simple; n.s. vs CatBoost; beats net |
| online | absadjustment | .725 [.688, .757] | +.009 [−.002, +.023] | +.012 [+.005, +.019] | passes vs simple; n.s. vs CatBoost; beats net |
| lab | score | .610 [.581, .638] | −.016 [−.043, −.000] | +.019 [+.004, +.039] | passes vs simple; CatBoost better; beats net |
| lab | restr_score | .607 [.573, .639] | +.003 [−.009, +.016] | +.011 [+.002, +.022] | passes vs simple; n.s. vs CatBoost; beats net |
| lab | adjustment | .610 [.581, .638] | −.016 [−.043, −.000] | +.019 [+.004, +.039] | passes vs simple; CatBoost better; beats net |
| lab | absadjustment | .648 [.611, .684] | −.004 [−.018, +.008] | +.023 [+.008, +.039] | passes vs simple; n.s. vs CatBoost; beats net |
| class | score | .624 [.559, .686] | −.010 [−.069, +.048] | +.050 [−.003, +.128] | fails vs simple; n.s. vs CatBoost; n.s. vs net |
| class | restr_score | .636 [.577, .696] | +.009 [−.008, +.032] | +.012 [−.008, +.040] | fails vs simple; n.s. vs CatBoost; n.s. vs net |
| class | adjustment | .624 [.559, .686] | −.010 [−.069, +.048] | +.050 [−.003, +.128] | fails vs simple; n.s. vs CatBoost; n.s. vs net |
| class | absadjustment | .636 [.571, .769] | +.011 [−.012, +.034] | +.000 [−.021, +.033] | fails vs simple; n.s. vs CatBoost; n.s. vs net |

C3 passes the rule against CatBoost, depth 4 in **1 of 16 groups** (all ×
adjustment: +.011 [+.001, +.022]). CatBoost is clearly better in 2 groups
(lab × score and lab × adjustment: −.016 [−.043, −.000]); in the other 13
groups C3 and CatBoost are not clearly different. C3 beats the tuned net
by the rule in **10 of 16 groups**, and the net is never clearly better.
C3 has the higher point AUC in 14 of the 16 groups (S1 is higher only in
lab × score and lab × adjustment). The learned S1 weights favour CatBoost
in every group: the mean raw log-odds weight is +0.10 to +0.82 for
CatBoost and −0.07 to +0.27 for the tuned net (near zero in online × score
and online × adjustment).

**So the round 7 pass does not hold across the groups.** S1's 16-group
check shows no clear overall winner: S1 beats CatBoost, depth 4 by the
rule in 2 of 16 groups, C3 in 1 of 16, and CatBoost is clearly better in
1 (vs S1) or 2 (vs C3) groups; in 13 of 16 groups the blends and CatBoost
are not clearly different. C3 is the strongest blend by point AUC (.654 on
all data; higher than S1 in 14 of 16 groups, and never clearly behind S1),
but it does not pass the rule against CatBoost, depth 4 either. CatBoost,
depth 4 (.644) stays the best single model, and the blends are at most a
small, not clear, gain.

**Verdict:** my r prediction holds: no score and no study type reaches
r = .30. For AUC, the simple model stays below .60 (outside the tiny class
group), while CatBoost is at or above .60 in all 12 groups outside class.
CatBoost passes the rule in 12 of 16 groups, and the tuned neural net also
passes in 12 of 16 (it gets .591 to .714 outside class, below .60 in 3 lab
cells). But the tuned net does not beat CatBoost by the rule in any of the
16 groups: 13 are not clearly different, and CatBoost is clearly better in
lab with `score` and `adjustment` (.626 vs .591) and lab with
`absadjustment` (.653 vs .625). So the trees and the tuned net reach a
clear edge in prediction, but the gain comes mostly from question facts
(which anchor a person saw, the task type), and the reliability r stays low.
Rounds 4–6 (32 CatBoost settings and 10 blends) do not change the best
model: none passes the rule vs CatBoost, depth 4. Round 7 changes it only
just: the 2-model stack S1 (CatBoost, depth 4 + tuned net, weights learned
on the training folds only) reaches .650 and passes the rule vs CatBoost,
depth 4 (+.006 [+.000, +.015]), but the lower end is only +.0001 and it
does not clearly beat the tuned net (+.004 [−.007, +.014]). Round 8 shows
that this pass does not hold across the other 15 groups: S1 beats
CatBoost, depth 4 by the rule in 2 of 16 groups and C3 in 1 of 16, and
CatBoost is clearly better in 1 (vs S1) or 2 (vs C3) groups. In 13 of 16
groups the blends and CatBoost, depth 4 are not clearly different. C3 has
the higher point AUC in 14 of 16 groups and never loses to S1 by the rule.
So the best point AUC is the C3 blend (.654); by the rule there is no clear
overall winner: CatBoost, depth 4 (.644) stays the best single model, and
the blends are at most a small, not clear, gain. The designs show a
predictable pattern, not a strong stable bias in people.

## Extra checks (24 December 2026)

After the report above was written, I ran four more checks on the same
computer:

1. I ran the 16-group Round 8 check again from the script.
2. I tested one more model family, NVIDIA Kumo Tabular.
3. I tested a fairer label that does not favour one anchor group.
4. I tested S1 and C3 on held-out studies (new studies and new people).

None of them changes the main result or the rule verdicts above.

### Repeat of Round 8

**Question:** are the saved Round 8 numbers the ones this code and data give?

I ran `scripts/model_race_stack_by_subset.py` again, with the same code,
settings and seed (the script saves each group as it finishes, so a stopped
run can pick up where it stopped). The first try stopped at 15 of 16 groups;
the restart finished the last group in 12 s. The new files have the `local_`
prefix and the committed Round 8 files were not changed.

**Result: the 16 groups match the saved Round 8 results exactly** (compare
file `out/local_round8_compare.txt`):

- 35 numeric columns (rows, questions, AUCs, 95% ranges, gaps, mean
  weights): the largest difference is **0.000e+00**;
- the learned S1 weights for each fold and the fold AUC lists of S1 and C3
  are identical in all 16 groups;
- no rule flag changed: S1 passes vs the simple model in 12 of 16, beats
  CatBoost, depth 4 in 2 (all × score, online × absadjustment); C3 passes
  vs the simple model in 12 of 16 and beats CatBoost, depth 4 in 1 (all ×
  adjustment); CatBoost, depth 4 is clearly better than S1 in 1 group and
  than C3 in 2.

This shows that the saved Round 8 numbers can be reproduced exactly from
the code and data. It is a check of the code, not new evidence about people.

### NVIDIA Kumo Tabular (single table)

**Question:** does a ready-made model from NVIDIA do better than my models
on the same task?

**The model:** NVIDIA Kumo Tabular (`structured-data-models` 0.4.0), the
single-table task (not the Relational version). It reads a list of example
rows (the "context") and then guesses new rows: here, the rows of the
held-out fold.

**What stayed the same:** the 60,343 rows, the top-third label, the 5 folds
by question (seed 20261220) and the 57 features, rebuilt inside each fold
from the 4 training folds only. The context is 8,000 rows drawn from the 4
training folds only (seed 20261220). Checks: no held-out question and no
held-out row is in the context, and replacing the held-out fold pull ranks
with a fixed number changed no feature value (largest shift 0.0). One fit
per fold, then it guessed every row of the held-out fold in batches of 500
(no sample).

**What was different: the hardware.** This Mac (Apple M1, 8 GB RAM) has no
NVIDIA GPU (`torch.cuda.is_available()` is False), and the Apple GPU path
fails in the Kumo program with an error about number format (float64). So
all Kumo runs used the CPU. That is slower and needs the 8 GB memory, so
only small settings were tried.

**Tuning (fold 4 only).** I fitted on question folds 1, 2, 3 (36,887 rows)
and validated on fold 4 (11,273 rows, 70 questions); fold 0 was not used. I
report every setting tried (size small in all; "estimators" = how many Kumo
models it builds and averages):

| Context rows | Estimators | Inner AUC | Note |
|---:|---:|---:|---|
| 2,000 | 2 | .6193 | fit 51.7 s, predict 159.5 s |
| 8,000 | 2 | **.6360** | fit 253.3 s, predict 82.5 s |
| 2,000 | 4 | .6186 | fit 18.0 s, predict 284.8 s |
| 2,000 | 8 | — | stopped during prediction (no result) |

More context helped (+.017 from 2,000 to 8,000 rows); more estimators at
2,000 rows did not (.6186 with 4 vs .6193 with 2). Not run: context 16,000
or 32,000 rows and the medium and large sizes (CPU time and memory).
**Setting fixed before the outer folds were scored:** size small, 2
estimators, 8,000-row context, batch 500, seed 20261220.

**Final 5 folds** (no run ran out of memory; peak 4.5 GB):

| Fold | Rows | Questions | Kumo AUC |
|---|---:|---:|---:|
| 0 | 12,183 | 71 | .6462 |
| 1 | 10,185 | 70 | .6699 |
| 2 | 12,773 | 70 | .6018 |
| 3 | 13,929 | 70 | .6127 |
| 4 (tuning fold) | 11,273 | 70 | .6383 |
| **Pooled** | **60,343** | **351** | **.628295** |

Kumo pooled AUC **.628**, 95% range **[.590, .663]**. On folds 0–3 only
(never used in tuning): .626. Fold AUCs are lower than S1 and C3 on all 5
folds; Kumo is higher than CatBoost, depth 4 on folds 0 and 4 only.

**Against the other models** (paired 95% range over questions, same rule):

| Model | AUC | Kumo − model [95% range] | Verdict |
|---|---:|---:|---|
| one earlier answer | .519 | +.110 [+.071, +.144] | Kumo clearly higher |
| simple logistic | .537 | +.092 [+.058, +.126] | Kumo clearly higher; **passes vs the simple model** |
| hist GBDT, 31 leaves | .636 | −.008 [−.031, +.015] | not clearly different |
| CatBoost, depth 4 | .644 | −.016 [−.035, +.001] | not clearly different |
| 5-seed CatBoost, depth 5 | .644 | −.016 [−.031, −.001] | the reference is clearly higher |
| tuned net | .647 | −.018 [−.041, +.000] | not clearly different |
| S1 | .650 | −.022 [−.040, −.006] | S1 is clearly higher |
| C3 | .654 | −.025 [−.043, −.010] | C3 is clearly higher |

**Verdict:** Kumo passes the rule against the simple model (AUC .628 > .537
and the range for the gap to one earlier answer is fully above 0). It does
not beat any stronger model: it is not clearly different from CatBoost,
depth 4, the tuned net or the hist GBDT, and it is clearly below the 5-seed
CatBoost, S1 and C3. So the best models stay as they are in Test 3.

### Fair label: top third inside each anchor group

**Question:** how much of the main-label result comes from the link
between the anchor a person saw and the label?

**Why ask:** the main label (top third of pull across the question) is not
balanced across anchor groups. I looked at the 240 questions that had both
a low anchor and a high anchor (10 or more people each). Low means the
anchor sits in the lowest quarter of that question's anchor range; high
means the highest quarter. In these questions, people who saw the low
anchor are in the top third **.375** of the time, and people who saw the
high anchor **.288** of the time (mean over the 240 questions). The low
group is higher in 140 of 240 questions (sign test p = .012). So the anchor
a person saw predicts the main label.

**What I did:** the fair label marks the top third of pull inside each
(question, anchor group) separately. I kept only the 240 questions and
their low and high anchor rows: 44,403 rows (low 22,258, high 22,145), 53
feature columns on this subset (same feature recipe), 5 new folds by
question (seed 20261220). The models are the same as above: simple
logistic, CatBoost, depth 4, the tuned net, and S1 (nested weights fitted
on training folds only).

**Label balance** (share of rows labelled 1, mean over the 240 questions):

| Label | Low | High | Mean difference | Size-weighted difference |
|---|---:|---:|---:|---:|
| main label (top third across the question) | .375 | .288 | +.087 | −.018 |
| **fair label (top third inside each anchor group)** | **.335** | **.334** | **+.001** | **−.000** |

Under the fair label the low group is higher in 104 of 240 questions and
the high group in 110 (26 ties; sign test p = .73). The fair label marks
14,811 of the 44,403 rows as 1 (the main label marks 14,634 of the same
rows). So the fair label removes the balance gap.

**AUC on the fair label** (same rows and folds):

| Model | Fair-label AUC |
|---|---:|
| one earlier answer | .530 |
| simple logistic | .552 |
| tuned net | .559 |
| CatBoost, depth 4 | .562 |
| S1 | .562 |

- S1 − one earlier answer: +.032 [+.022, +.043] → S1 **passes vs the simple
  model**.
- S1 − simple logistic: +.011 [+.005, +.016].
- S1 − CatBoost, depth 4: +.001 [−.001, +.003] → not clearly different.
- S1 − tuned net: +.004 [−.001, +.009] → not clearly different.

**Verdict:** with the fair label the balance gap is gone, and every model
scores much lower than on the main label: S1 gets .562 instead of .650, and
its gain over one earlier answer falls from +.131 to +.032. S1 still passes
the rule against the simple model, and it is not clearly different from
CatBoost, depth 4. This fits the rest of the report: most of the main-label
AUC comes from the link between the anchor a person saw and the label, not
from a stable bias in people. This is an extra check only: it uses 240
questions, drops the middle anchors, and uses new folds, so its numbers
should not be compared one by one with the main table.

### Raw class data

**Question:** where do the class rows come from, and why are there so few?

- In the raw file (`data/opaq_70a.csv`, 95,735 rows), experiment type 3
  (class) has **659 rows from 3 studies** (7 questions, 259 people):
  Genschow, 2019 (528 rows, 3 questions), Pavlovic, 2022 (72 rows, 3
  questions) and Dohle, 2021 (59 rows, 1 question, 59 people).
- **Dohle, 2021 has no true_value in all 59 rows** (anchors 1 and 90; the
  score is NA in all 59 rows).
- The clean file (`out/opaq_clean.csv`) has **600 class rows from 2 studies**
  (Genschow 528, Pavlovic 72; 6 questions; 4 outlier rows dropped). The
  model rows (people with 2 or more scored questions) are 596 class rows
  from 6 questions, 200 people, 2 studies.
- So the class group rests on 2 studies, not 3. Saved in
  `out/local_raw_class_check.txt` (script `scripts/local_raw_class_check.py`).

### Held-out studies

**Question:** do S1 and C3 hold on new studies and new people, not only on
new questions?

**Why ask:** the main analysis splits by question. The same people appear
in the training folds and the test fold, and the person's other-answer
features come from their answers in the training folds. In real use, a new
person has no training-fold answer.

**What I did:** I made 5 folds by study (7 of the 35 studies each, no study
split; 60,343 rows, 351 questions). Every held-out fold has new studies and
new people, so the 3 other-answer features are (0, 0, missing=1) for every
held-out row (checked). The models use only question and study facts for
held-out rows. Models: simple logistic, CatBoost depth 4, tuned net, hist
GBDT 31 leaves, S1, and C3. `one_same` = the person's pull rank on the first
of their other questions (by name) inside the held-out study (0.5 when
none). `one_train` = the literal training-fold-only baseline (0.5 for every
row). Same rule as before; paired bootstrap over questions (primary) and
extra over the 35 studies.

| Model | Pooled AUC | 95% range (questions) |
|---|---:|---:|
| one_train (constant .5) | .500 | — |
| one_same | .526 | [.517, .536] |
| simple logistic | .523 | [.503, .543] |
| CatBoost, depth 4 | .583 | [.541, .623] |
| tuned net | .525 | [.493, .559] |
| hist GBDT, 31 leaves | .575 | [.534, .613] |
| S1 | .560 | [.520, .597] |
| C3 | .556 | [.521, .594] |

- S1 − one_same: +.034 [−.008, +.075] → **fails** the rule (the range
  includes 0). C3 − one_same: +.030 [−.006, +.069] → **fails** the rule.
- S1 − CatBoost, depth 4: −.022 [−.037, −.008]; C3 − CatBoost, depth 4:
  −.026 [−.048, −.007] → CatBoost, depth 4 is clearly higher than both.
- S1 − simple logistic: +.037 [+.005, +.069]; C3 − simple logistic: +.033
  [−.000, +.069] → S1 is clearly higher than the simple model, C3 is not.
- With the training-fold-only `one_train` (.5): S1 +.060 [+.020, +.097], C3
  +.056 [+.021, +.094], simple +.023 [+.003, +.043].
- Resampling by study (extra): S1 − one_same +.034 [−.029, +.108] (not
  clearly different); S1 − CatBoost, depth 4 −.022 [−.037, +.000] (not
  clearly different); C3 − CatBoost, depth 4 −.026 [−.053, +.001] (not
  clearly different).

**Verdict:** on new studies and new people the models are much lower
(S1 .560, C3 .556) than on new questions for known people (.650, .654).
By the fixed rule, S1 and C3 fail against one earlier answer, and CatBoost,
depth 4 (.583) is clearly higher than both. The main model result is for
known people on new questions. This does not show that no stable bias
exists; the question is not settled. Saved in
`out/local_holdout_studies_summary.txt` and `out/local_holdout_studies.csv`
(script `scripts/local_holdout_study.py`).

## Limits

- Class is small (596 rows, 6 questions, 2 studies; the raw class rows come
  from 3 studies, but Dohle 2021 has no true value — see Extra checks). Field
  and mixed have no rows in the data.
- The simulation is a pretend test with a strong bias and small noise. It
  does not show that real people are consistent.
- I tried 14 models in round 1, 9 tree models in round 2, 15 neural-net
  settings in round 3, 32 CatBoost settings in round 4, 10 blends in rounds
  5–6, 2 stacked blends in round 7, and 2 blends (S1 and C3) in the 16
  groups in round 8. The best of all these can look better by chance, and
  most settings were compared on the same 5 folds. The fixed rules and the
  score and study-type checks reduce this risk, but do not remove it.
  LightGBM and XGBoost were not run (missing system library).
- The stacked blend S1 passes the rule vs CatBoost, depth 4 by a very small
  margin in the all-data score column only (lower end +.0001), and it does
  not clearly beat the tuned net there (+.004 [−.007, +.014]). In the 16
  groups, S1 beats CatBoost, depth 4 by the rule in only 2 of 16, and
  CatBoost is clearly better in 1 of 16. The C3 blend (fixed 0.5/0.5
  weights) has the best point AUC in most groups, but it beats CatBoost by
  the rule in only 1 of 16 groups. Both blends use base models and settings
  chosen in earlier rounds on the same rows, so the group checks do not
  undo that earlier selection.
- I tuned the neural net (15 settings: 8 to 128 hidden units, 120 to 600
  steps). The best setting reached .647 but did not clearly beat CatBoost
  (+.003 [−.012, +.020]). Other net designs (more layers, other learning
  rates) were not tried.
- The best models are harder to read than logistic regression. Their AUC
  must not be read as "people have a strong stable bias": the reliability r
  stays low, and the gain comes mostly from which anchor a person saw and
  the task type.
- The Kumo Tabular test ran on the CPU only (no NVIDIA GPU on this Mac, and
  the Apple GPU path fails in the Kumo program). Only the small size with
  2,000 or 8,000 context rows was tried; 16,000 or 32,000 rows and the
  medium and large sizes were not run. I tested one Kumo model family
  (single table), and the setting was chosen on fold 4 only, so fold 4 is
  not untouched.
- The fair-label check uses only the 240 questions that had both a low and
  a high anchor, drops the middle anchors, and uses new folds. Its AUCs are
  lower than on the main label (the label is balanced across anchor groups,
  but the rows and folds are also different). Its numbers are an extra
  check, not a replacement for the main table.
- The main models were checked on held-out questions, not held-out studies
  in the main table. On held-out studies (new studies and new people), S1
  (.560) and C3 (.556) fail the rule against one earlier answer, and
  CatBoost, depth 4 (.583) is clearly higher than both. The .65 result holds
  for known people on new questions, not for new people or new studies.

## What I would do next

- Get more class data and more lab questions.
- Test the anchor-position effect directly: compare the low-anchor and
  high-anchor groups inside the same question, and check whether the
  top-third label is fair across anchor groups (started on 24 December; see
  Extra checks).
- Try the missing tree programs (LightGBM, XGBoost) and other net designs
  (more layers, other learning rates) for a fair comparison, under the same
  fixed rule.
- Keep the rule: AUC .60 or more, or r .30 or more, in a group that is not
  tiny, would change my mind.

## Where the numbers come from

- Day 1: `out/reliability_summary*.txt`, `out/reliability_by_study*.csv`,
  `out/fig_reliability.png`.
- Test 1: `out/sim_recovery.csv`, `out/sim_recovery_summary.txt`,
  `out/sim_recovery_zero.csv`, `out/sim_recovery_zero_summary.txt`,
  `out/fig_sim_recovery.png`, `out/fig_sim_recovery_zero.png`.
- Test 2: `out/partb_results.csv`, `out/partb_summary.txt`,
  `out/model_race.csv`, `out/model_race_summary.txt`,
  `out/model_race_drivers.txt`, `out/model_race_gbdt.csv`,
  `out/model_race_gbdt_summary.txt`, `out/model_race_gbdt_why.txt`,
  `out/model_race_nn_tune.csv`, `out/model_race_nn_tune_summary.txt`,
  `out/model_race_nn_tune_why.txt`, `out/model_race_extra_feat_summary.txt`,
  `out/model_race_cat_tune.csv`, `out/model_race_cat_tune_summary.txt`,
  `out/model_race_blend.csv`, `out/model_race_blend_summary.txt`,
  `out/model_race_blend2.csv`, `out/model_race_blend2_summary.txt`,
  `out/model_race_stack.csv`, `out/model_race_stack_summary.txt`,
  `out/model_race_stack_by_subset.csv`,
  `out/model_race_stack_by_subset_summary.txt`,
  `out/fig_model_race.png`, `out/progress_deck_year11.pptx`.
- Test 3: `out/week3_table.csv`, `out/week3_by_type.csv`,
  `out/model_race_by_subset.csv`, `out/model_race_by_subset_summary.txt`,
  `out/model_race_gbdt_by_subset.csv`,
  `out/model_race_gbdt_by_subset_summary.txt`,
  `out/model_race_nn_tune_by_subset.csv`,
  `out/model_race_nn_tune_by_subset_summary.txt`,
  `out/fig_gbdt_by_subset.png`, `out/fig_nn_by_subset.png`.
- Extra checks (24 December 2026): `out/local_model_race_stack_by_subset.csv`,
  `out/local_model_race_stack_by_subset_summary.txt`,
  `out/local_round8_compare.txt`; Kumo: `out/local_kumo_full_summary.txt`,
  `out/local_kumo_tuning.jsonl`, `out/local_kumo_runs_note.txt`,
  `out/local_kumo_full_oof.csv`, `out/local_kumo_full_fold0.json` to
  `fold4.json` and `out/local_kumo_full_fold0_pred.csv` to `fold4_pred.csv`;
  reference models: `out/local_refs_oof.csv`,
  `out/local_refs_oof_summary.txt`; fair label:
  `out/local_anchor_fair_label_summary.txt`,
  `out/local_anchor_fair_label_per_question.csv`,
  `out/local_anchor_fair_label_oof.csv`; anchor split:
  `out/local_anchor_within_question.txt`; raw class data:
  `out/local_raw_class_check.txt`; held-out studies:
  `out/local_holdout_studies_summary.txt`,
  `out/local_holdout_studies.csv`; repeats: `out/local_sim_recovery*`,
  `out/local_check_folds.txt`; all settings, commands and checks:
  `out/local_report.md`.
- Code (run from the project root): `scripts/reliability_check.py`,
  `scripts/sim_recovery.py`, `scripts/partb_model.py`,
  `scripts/model_race.py`, `scripts/model_race_drivers.py`,
  `scripts/model_race_by_subset.py`, `scripts/model_race_gbdt.py`,
  `scripts/model_race_gbdt_why.py`, `scripts/model_race_gbdt_by_subset.py`,
  `scripts/model_race_nn_tune.py`, `scripts/model_race_nn_tune_why.py`,
  `scripts/model_race_nn_tune_by_subset.py`,
  `scripts/model_race_extra_feat.py`, `scripts/model_race_cat_tune.py`,
  `scripts/model_race_blend.py`, `scripts/model_race_blend2.py`,
  `scripts/model_race_stack.py`, `scripts/model_race_stack_by_subset.py`,
  `scripts/make_progress_deck_year11.py`,
  `scripts/week3_robustness.py`,
  `scripts/make_model_race_fig.py`,
  `scripts/make_nn_subset_fig.py`, `scripts/make_gbdt_subset_fig.py`.
- Code for the 24 December extra checks: `scripts/local_kumo_common.py`,
  `scripts/local_kumo_run.py`, `scripts/local_refs_oof.py`,
  `scripts/local_refs_cheap.py`, `scripts/local_anchor_fair_label.py`,
  `scripts/local_compare_round8.py`, `scripts/local_raw_class_check.py`,
  `scripts/local_holdout_study.py`
  (with `PYTHONPATH=/tmp/pylib_boost`; the Kumo runs use
  `/tmp/kumo_env/bin/python` with `structured-data-models`).

## References

- Efron, B. (1979). Bootstrap methods: Another look at the jackknife.
  *The Annals of Statistics, 7*(1), 1–26. https://doi.org/10.1214/aos/1176344552
- Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2014).
  *Multivariate data analysis* (7th ed.). Pearson Education Limited.
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area
  under a receiver operating characteristic (ROC) curve. *Radiology,
  143*(1), 29–36. https://doi.org/10.1148/radiology.143.1.7063747
- Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R.,
  Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S.,
  Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H.,
  Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., …
  Oliphant, T. E. (2020). Array programming with NumPy. *Nature,
  585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing
  in Science & Engineering, 9*(3), 90–95.
  https://doi.org/10.1109/MCSE.2007.55
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B.,
  Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V.,
  Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &
  Duchesnay, É. (2011). Scikit-learn: Machine learning in Python.
  *Journal of Machine Learning Research, 12*, 2825–2830.
  https://jmlr.org/papers/v12/pedregosa11a.html
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A.
  (2018). CatBoost: Unbiased boosting with categorical features. In
  *Advances in Neural Information Processing Systems 31* (pp. 6638–6648).
  Curran Associates. https://arxiv.org/abs/1706.09516
- Python Software Foundation. (2021). *Python 3.9.6* [Computer software].
  https://www.python.org/downloads/release/python-396/
- Röseler, L., Weber, L., Helgerth, K., Stich, E., Günther, M.,
  Tegethoff, P., Wagner, F., Antunovic, M., Barrera-Lemarchand, F.,
  Halali, E., Ioannidis, K., Genschow, O., Milstein, N., Molden, D. C.,
  Papenmeier, F., Pavlovic, Z., Rinn, R., Schreiter, M. L., Zimdahl,
  M. F., ... Schütz, A. (2022). The Open Anchoring Quest Dataset:
  Anchored estimates from 96 studies on anchoring effects. *Journal of
  Open Psychology Data, 10*(1), 16. https://doi.org/10.5334/jopd.67
- Röseler, L., Weber, L., Helgerth, K., Stich, E., Günther, M.,
  Tegethoff, P., … Schütz, A. (2024). Correction: The Open Anchoring Quest
  Dataset: Anchored estimates from 96 studies on anchoring effects.
  *Journal of Open Psychology Data, 12*(1), 8.
  https://doi.org/10.5334/jopd.92
- Röseler, L., Weber, L., Helgerth, K. A. C., Stich, E., Günther, M.,
  Tegethoff, P., Wagner, F. S., & Schütz, A. (2024). Measurements of
  susceptibility to anchoring are unreliable: Meta-analytic evidence from
  more than 50,000 anchored estimates. *Meta-Psychology, 8*, MP.2022.3236.
  https://doi.org/10.15626/MP.2022.3236
- Röseler, L., Weber, L., & Schütz, A. (2021). *OpAQ: Open Anchoring
  Quest* [Data set: files `opaq_70a.csv` and `opaq_results.xlsx`,
  downloaded 22 December 2026]. OSF. https://doi.org/10.17605/OSF.IO/YGNVB
- Weber, L., & Röseler, L. (2025). Testing the reliability of anchoring
  susceptibility scores. *Europe's Journal of Psychology, 21*(1), 1–10.
  https://doi.org/10.5964/ejop.9891

**How the references are used.** Röseler et al. (2022) and the OSF data set
(Röseler, Weber, & Schütz, 2021) are the source of all data and of the
4 published scores. The 2024 correction adds co-authors who were left out
of the 2022 paper; it does not change the data or the numbers used here.
Hanley and McNeil (1982) gives the standard meaning and use of the AUC.
Efron (1979) introduced the bootstrap. Prokhorenkova et al. (2018) is the
paper for CatBoost. Pedregosa et al. (2011) is the paper for scikit-learn
(the hist GBDT model). NumPy (Harris et al., 2020), Matplotlib (Hunter,
2007) and Python (Python Software Foundation, 2021) are the software used.
The average inter-item correlation of .126 is reported in Röseler et al.
(2024), a meta-analysis of 146 study-by-score correlations (the score
means run from .107 to .164). Weber and Röseler (2025) report very low or
zero reliability for all four scores in a new sample (N = 78). The value
.30 is a rough benchmark for an average inter-item correlation (Hair et
al., 2014, cited in Röseler et al., 2024). With only two items, r = .30
implies a low reliability, so .30 is not a general line for a "reliable"
measure. This report keeps the .30 line only because it was fixed in the
project plan.
