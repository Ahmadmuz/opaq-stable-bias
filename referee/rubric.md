# Referee rubric (fixed)

This rubric is the same for every run of the referee agent. Do not change it
between runs. If a future run needs a new criterion, add it in a new version
of this file and record the change in the review.

## How to score

Each of the 8 criteria gets a whole-number score from 0 to 4.

| Score | Meaning |
|---:|---|
| 0 | Missing, or not usable. |
| 1 | Major problem. The criterion is present but not met. |
| 2 | Partial. There is real work, but a clear gap remains. |
| 3 | Solid. Meets the standard for a careful student research report. |
| 4 | Meets the standard of a peer-reviewed journal article. |

The **overall score** is the unweighted mean of the 8 criteria (0 to 4,
round to 1 decimal place). Then pick one overall rating:

| Overall score | Rating | What it means |
|---:|---|---|
| 0.0 to 1.4 | **Not publishable yet** | The central claim is not supported, or the work cannot be checked. |
| 1.5 to 2.2 | **Not publishable yet (promising student project)** | Good question and honest work, but a journal would reject without major new analysis or data. |
| 2.3 to 2.9 | **Workshop / student journal** | A small, honest contribution that could appear in a school or early-career workshop, a student journal, or as a replication note after revisions. Not a main psychology journal yet. |
| 3.0 to 3.4 | **Conference** | A peer-reviewed conference paper or poster with clear, new, well-supported findings. |
| 3.5 to 4.0 | **Journal** | A full peer-reviewed journal article. |

If the work is mostly a replication of an already-published result, the
**Novelty** score cannot be above 2, and the overall rating cannot be
**Journal** even if every other criterion is high.

## The 8 criteria

1. **Research question.** Is the question clear, answerable with the data, and
   worth asking? Does it separate the *average* anchoring effect from a
   *stable person-level bias* (a trait that shows in the same person across
   questions)? Does it say what answer would change the author's mind?
2. **Design.** Do the analysis choices fit the question? Are train/test
   splits at the right level (question, person, study)? Is there a
   pre-fixed rule or plan? Does the simulation test what the text says?
3. **Data.** Is the data source clear, legal to use (credit given), and
   described with exact counts? Are exclusions listed? Are small groups
   flagged? Is the sample wide enough to support the claim?
4. **Analysis.** Is the analysis correct and complete for the claim? Are
   all models and settings reported, pass or fail? Is the comparison
   baseline fair? Are the main checks (by score, by study type, extra
   checks) run with the same rule?
5. **Confounds and alternative explanations.** Does the report name the
   other reasons the result could appear? Does it test them (for example,
   anchor position or task type instead of a stable person bias)? Does the
   main claim stay honest when a confound is removed?
6. **Statistics.** Are the statistics the right tool and used correctly?
   Are uncertainty ranges reported? Is the resampling unit right (question
   or study)? Are many comparisons handled? Is the reliability statistic
   named correctly (inter-item correlation is not test-retest)? Are
   thresholds cited?
7. **Novelty.** Does the work add something new? Has the literature been
   checked with links? Does the report say what is a replication and what
   is new? Is the new part strong enough to be called a finding?
8. **Reporting.** Can a reader find every claim's evidence file, check the
   numbers, and reproduce the work? Are limits clear? Are overclaims
   absent? Are all output files that matter actually reported?

## Required sections in every review

The review must contain, in this order:

1. **What I checked** (commands, files, literature searched, date).
2. **Claim and number audit** (every claim has an output file; each
   mismatch or overclaim listed; no edits to the author's files).
3. **Rubric scores** (table of 8 scores, one short judgement each, overall
   score and rating).
4. **New findings** (claim, evidence file, confidence; "pattern only, not
   yet a finding" where it applies).
5. **Scientific gaps filled** (paper that left the gap open, with link; or
   "fills no major gap yet").
6. **Weaknesses that stop publication, and the concrete fix** for each.
7. **Ranked fix list** to reach publication standard, with rough effort.
   Include an honest statement of what this data and level can and cannot
   reach, and what a PhD-level bar would need.
8. **Sources checked** (links, with what each source showed).

## Rules for the referee

- Use simple English. Explain each technical term the first time you use it.
- Check novelty against the real literature with links. Never say a gap is
  filled or a finding is new unless you checked and can cite what you
  checked.
- Say "not established" when the evidence is weak.
- Small and defensible is better than large and exaggerated.
- Do not edit the author's data, scripts, results, or report text. List
  problems in the review instead.
- Keep a clear line between: (a) what the output files show, (b) what the
  report says, and (c) what the literature says.
