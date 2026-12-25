# Report changelog — 25 December 2026 (Phase 0 fixes)

This file records the edits to `out/final_report.md` made after the referee
review of 25 December 2026 (`referee/review-2026-12-25.md`, items 1–6 and
fixes 1–4). No file in `data/`, `scripts/` or any saved result in `out/` was
changed. Only the report text and `referee/` files changed.

## Edits and reasons

1. **Held-out-studies result reported (review section 2 item 1).**
   - The "Extra checks" introduction now lists four checks, not three, and
     adds "Held-out studies".
   - A new subsection "Held-out studies" reports the saved output
     `out/local_holdout_studies_summary.txt`: 5 folds by study, new studies
     and new people; S1 .560, C3 .556, CatBoost depth 4 .583, one_same .526;
     S1 and C3 fail the rule against one earlier answer; CatBoost depth 4 is
     clearly higher than both; the study-level bootstrap is also given.
   - The bullet in "What I would do next" that asked for this check was
     removed, because the check is now done and reported.
   - "Limits" gains a bullet that states the .65 result holds for known
     people on new questions, not for new people or new studies.
   - "Where the numbers come from" now lists
     `out/local_holdout_studies_summary.txt`, `out/local_holdout_studies.csv`
     and `scripts/local_holdout_study.py`.

2. **Answer and abstract narrowed (review section 2 item 2).**
   - "The answer" now says the .648–.654 blend result is for people who
     already have other answers in the training folds, and adds the lower
     held-out-study (.560 / .556) and fair-label (.562) numbers.
   - The "Results" line now says the *average* for no score and no study
     type reaches .30, not that no study reaches .30.
   - The abstract "Conclusion" now states the .65 result is for known people
     on new questions and gives the lower held-out-study and fair-label
     numbers. It does not claim the question is settled.

3. **Citations and threshold corrected (review section 2 items 3–4).**
   - Added references: Röseler et al. (2024), *Meta-Psychology* 8,
     https://doi.org/10.15626/MP.2022.3236; Weber & Röseler (2025),
     *Europe's Journal of Psychology* 21(1), 1–10,
     https://doi.org/10.5964/ejop.9891; Hair et al. (2014), cited in
     Röseler et al. (2024).
   - Day 1 and "What I used" now cite Röseler et al. (2024) for the .126
     average, and say .30 is a rough benchmark for an average inter-item
     correlation, not a general line for a reliable measure.
   - Day 1 now gives the per-score count of studies at or above .30:
     `score` 2 of 35, `restr_score` 4 of 35, `adjustment` 6 of 35,
     `absadjustment` 1 of 35 (from `out/reliability_summary*.txt`).
   - The final note under "References" was rewritten. It no longer says
     .126 and .30 have no paper behind them.
   - The held-out-studies subsection says "the question is not settled".
     The report makes no claim that a new reliable measure exists.

## Not used

- Majeed & Ahmed (2025), *Journal of Cultural Analysis and Social Change*
  10(4), https://doi.org/10.64753/jcasc.v10i4.3653, was read only as an
  abstract. Its claim of an 18-item anchoring scale with split-half r = .75
  and test-retest r = .73 is **unverified**. No sentence in the report
  depends on it.

## Checks run

- `python3 referee/collect_review_inputs.py` was re-run after the edits.
  The held-out-studies check now passes (the output is reported), and the
  provenance check now passes (the meta-analysis and the benchmark source
  are cited). See `referee/review-inputs.md`.
- The review itself (`referee/review-2026-12-25.md`) was left unchanged as
  the record of that run.

## Entry — 25 December 2026 (publication package)

- Built the publication package in a new `paper/` folder:
  `MANUSCRIPT.md`, `VENUE.md`, `COVER_LETTER.md`, `CHECKLIST.md`,
  `trace_numbers.py`, and the generated `trace_numbers_report.txt`.
- Added one short "Paper" section to `README.md` that points to `paper/`.
- No file in `data/`, `scripts/`, `out/` or the existing `study/` results
  was changed. No new data were collected. No account was created, and
  nothing was posted or submitted.
- `python3 paper/trace_numbers.py` was run after the edits; the result is
  in `paper/trace_numbers_report.txt` and is reported with the package.
