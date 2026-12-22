# Week 2 Part B — summary and updated plan

Numbers come from `out/partb_results.csv`, `out/partb_summary.txt` and
`out/sim_recovery_summary.txt`. The figure is `out/fig_partb.png`.

## Week 2 Part B — the 200-word summary

**Week 2 Part B: the model**

I ran the model on the clean OpAQ file: 60,343 rows (one person on one
question) from 8,522 people, 35 studies and 351 questions. The label is 1
when the person is in the top third of pull on that question. That is the
1 in 3 people whose answer moved most toward the anchor. The logistic
regression model uses the question facts and how strongly the person was
pulled on other questions. It never sees the target answer. I split whole
questions into 5 folds; every test question is new.

On new questions, the model's AUC is .537 (95% interval .512 to .556).
Random guessing is .500. My prediction was .55, so this is close.

The biggest-group baseline gets 66.7% right, but its AUC is .500.
The one-item baseline gives AUC .519. The model is .018 higher (95% interval
−.006 to +.038), so it is not clearly better than one single question.

The 4 scores give AUC .537, .537, .537 and .571. By study type: .535
(online), .577 (lab) and .671 (class); field and mixed have no rows. Class is
small (596 rows, 6 questions); one answer gives .621. The message is
a small edge, not a strong signal.

---

## My three-predictions plan — updated with the results

**Name:** muzamel Tokhi  **Week:** 3  **Date:** 22 December 2026

**The question:** Can the published OpAQ designs detect a stable bias at all?

**Done so far:**
- Week 1, reliability check: average r = .064 (35 studies, 2,457 pairs).
- Week 2, Part A, simulation: recovery .768, .838, .861, .872 and .882 for
  1, 3, 6, 12 and 24 questions (all 4 scores give the same numbers).
- Week 2, Part B, model: AUC .537 (95% CI .512 to .556); one single
  question .519; random guess .500.
- Week 3, Test 3, robustness: AUC .537, .537, .537 and .571 by score;
  .535 online, .577 lab, .671 class (tentative). Reliability r: .064,
  .098, .133 and .078 by score; .067 online, .025 lab, .134 class (score
  column). Every r stays below .30 (see Test 3 below).

**My three predictions (written before the tests) and what happened:**

1. **Test 1 — Part A, the simulation.** Prediction: recovery stays near zero,
   even with 24 questions per person.
   - Why: the published r is .126, far below .30. If the scores do not hold
     together, recovery should stay low.
   - What happened: my prediction was wrong. Recovery is high at every
     length: .768 with 1 question, .838 with 3, .861 with 6, .872 with 12 and
     .882 with 24. All 4 scores give the same numbers. In the zero-bias
     control, the spread falls from .119 at 1 question to .034 at 24. In this
     simulation, with a strong stable bias and small noise, the designs can
     find it. So the low real r = .064 is not simply because the tests are
     too short.
   - What would change my mind: recovery climbing clearly with more
     questions. It rises a little, but it starts high, not near zero.

2. **Test 2 — Part B, the model.** Prediction: AUC ≈ .55 on new questions
   (random = .50). Compare with two baselines: the biggest group, and one
   single question.
   - Why: my reliability check gives r = .064. A weak link should give a
     model only a small edge.
   - What happened: AUC .537 (95% CI .512 to .556). This is close to .55.
     - Biggest group: always guess "not top third". Right 66.7% of the time,
       but AUC .500.
     - One single question: AUC .519.
     - Model minus one single question: +.018 (95% CI −.006 to +.038). The
       interval includes 0, so the model is not clearly better than one
       earlier answer.
   - What would change my mind: AUC clearly above .60. It is not: the top of
     the interval is .556.

3. **Test 3 — robustness.** Prediction: the answer stays the same for all 4
   scores and each study type. (In Week 1 I wrote this as "r stays below
   .30"; in Part B the same test is "AUC stays near .55, below .60".)
   - Why: the published values for the 4 scores run from .107 to .164.
   - What happened, by score (AUC, 95% CI, one-item AUC, model minus one
     item):

     | Score | AUC [95% CI] | One item | Model − one item |
     |---|---|---|---|
     | score | .537 [.512, .556] | .519 | +.018 [−.006, +.038] |
     | restr_score | .537 [.521, .552] | .524 | +.013 [−.001, +.026] |
     | adjustment | .537 [.512, .556] | .519 | +.018 [−.006, +.038] |
     | absadjustment | .571 [.534, .608] | .544 | +.027 [−.007, +.058] |

   - What happened, by study type (score column):

     | Study type | Rows | Questions | AUC [95% CI] | One item |
     |---|---|---|---|---|
     | online | 45,526 | 287 | .535 [.510, .561] | .516 |
     | lab | 14,221 | 58 | .577 [.527, .624] | .533 |
     | class | 596 | 6 | .671 [.625, .729] | .621 |
     | field | no rows | — | — | — |
     | mixed | no rows | — | — | — |

   - What happened, all combinations (looking for any score or study type
     with AUC at or above .60): outside the small class subset, the only cell
     at or above .60 is lab × absadjustment: .612 [.548, .676], one-item
     .579. All 4 class cells are at or above .60, but class has only 2
     studies and 6 questions, and one single question alone gives .621 there.
     I treat class as tentative. The all-studies rows by score stay below
     .58, so the message is still a small edge, not a strong signal.
   - Week 3: the reliability check r (mean of the study r's, 35 studies) is
     .064 (score), .098 (restr_score), .133 (adjustment) and .078
     (absadjustment). By study type (score column): .067 online, .025 lab
     and .134 class. All 12 score × study type r values stay below .30
     (the highest is adjustment, online: .159).
   - What happened: my prediction holds. No score and no study type reaches
     r = .30, and outside the tiny class group no group reaches AUC .60.
     `adjustment` has r = .133, just above the published .126, but far
     below .30. The message is still a small edge, not a strong signal.
   - What would change my mind: AUC clearly at or above .60, or r at or
     above .30, in a group that is not tiny.

**Done when:** I can explain r = .126 to a friend without notes, and I have
saved one figure and 200 words.

---

## Where the numbers come from

- Part B: `out/partb_results.csv` (all rows), `out/partb_summary.txt`,
  `out/fig_partb.png`.
- Part A: `out/sim_recovery_summary.txt`, `out/fig_sim_recovery.png`.
- Run Part B again: `PYTHONPATH=/tmp/pylib python3 scripts/partb_model.py`
