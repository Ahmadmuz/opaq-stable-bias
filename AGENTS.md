# Notes for AI agents

This repository is a Year 11 research project: **Can the published OpAQ
designs detect a stable bias at all?** It uses only the public OpAQ data
(CC BY 4.0). No new people were tested.

## Start here

- `out/final_report.md` — the full report: 3-sentence answer, abstract,
  what the data is, Day 1 (reliability), Test 1 (simulation), Test 2
  (models), Test 3 (group checks), limits, next steps, references.
- `README.md` — what each file is, and how to run every script.
- `out/progress_deck_year11.pptx` — 19-slide progress deck.

## Main numbers (22 December 2026)

- Data: 69,034 clean answers; 60,343 person-question rows, 8,522 people,
  35 studies, 351 questions, 57 features, 5 folds by question (seed 20261220).
- Reliability r by study: .064 to .133 (all below .30). Simulation with a
  strong bias: recovery .77 (1 question) to .88 (24 questions).
- AUC on new questions: simple logistic .5368; one earlier answer .5188;
  CatBoost depth 4 .6438; tuned net (128 units, 600 steps) .6465; best
  blends S1 .6501 (stack, weights learned on training folds only) and C3
  .6537 (fixed 0.5/0.5 log-odds average). The best models gain mostly from
  question facts (anchor position, task type), not a stable bias in people.
- 16 groups (4 scores x all / online / lab / class): S1 beats CatBoost
  depth 4 by the rule in 2 of 16 groups; C3 in 1 of 16; CatBoost is clearly
  better in 1 (vs S1) or 2 (vs C3); 13 of 16 are not clearly different.

## Honest rule (fixed before every run)

- A new model passes vs the simple model only if its AUC is higher and the
  paired 95% range (1,000 bootstrap resamples over questions) for
  AUC(new) - AUC(one earlier answer, .5188) is fully above 0.
- It replaces the best model only if its AUC is higher and the paired 95%
  range for AUC(new) - AUC(best) is fully above 0.
- Report every model and setting tried, pass or fail. Never tune on a test
  fold. New features or blend weights are built from training rows only.

## How to run

See `README.md` ("How to run the code"). Python 3.9 and numpy are enough
for the early scripts; the model rounds need catboost and scikit-learn
(`python3 -m pip install --target /tmp/pylib_boost scikit-learn catboost`,
then run with `PYTHONPATH=/tmp/pylib_boost`). The long rounds take 9 to 75
minutes. Rounds 7 and 8 check their numbers against the earlier files.

## Sources and care

- Data and the 4 published scores: Röseler et al. (2022), Journal of Open
  Psychology Data 10(1), 16, https://doi.org/10.5334/jopd.67, and the OSF
  data set https://osf.io/ygnvb/ (CC BY 4.0). Cite them if you reuse the
  data. The full list is in `out/final_report.md` (References).
- The numbers .126 (published average r) and .30 ("reliable" line) come
  from the project materials, not from a peer-reviewed paper.
- The same rows were used across many rounds. The fixed rules and the
  score / study-type checks lower the risk of a lucky result, but do not
  remove it. Do not describe the result as "people have a strong stable
  bias": the reliability r stays low.
