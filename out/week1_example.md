# Week 1 example — what finished work looks like

This is a worked example for your Week 1 tasks (deck: "Do these four things this
week", slide 13). The numbers are real: they come from the clean file
`out/opaq_clean.csv`. Use this page as a model. Copy the shape, not the words:
your own plan and summary should be in your own words.

---

## Part A — The reliability check: the result

**The question:** if I know how a person answered question 1, can I guess their
answer on question 2?

**How to run it:** from the project folder, run

```
python3 scripts/reliability_check.py
```

It reads `out/opaq_clean.csv` and needs no extra packages. This run uses the
`score` column: 0 = the estimate stayed on the anchor, 1 = it landed on the
true value. It writes the table, the figure and the summary (files listed at
the end). If matplotlib is installed you get `out/fig_reliability.png`; if
not, you get `out/fig_reliability.svg`. To use another score, add its name:
`python3 scripts/reliability_check.py restr_score`. The files then get the
suffix `_restr_score`.

**What the check did (the five steps on slide 10):**

1. Read the clean file: 69,034 rows.
2. Kept the 40 studies with 2 or more scored questions.
3. Made one row per person and one column per question. Two studies asked the
   same person the same item twice, with two anchors (20 and 80): 590 answers,
   1,180 rows. I averaged those rows first, so each person counts once per
   question. If I keep the high and low anchor as separate questions instead,
   the average is .073 on 4,106 pairs, and 1 study reaches .30. The
   conclusion is the same, so this rule does not decide the answer.
4. Correlated every pair of questions across the people who answered both. A
   pair counts if at least 10 people answered both. (The smallest pair had 15
   people, so every pair with shared people counted.)
5. Averaged the r's: per study first, then across studies. Each study counts
   once.

**The result:**

| Number | Value |
|---|---|
| Studies that can be checked | 35 of 40 |
| Studies that cannot be checked (no person answered both questions) | 5 |
| Question pairs | 2,457 |
| **Average of the study averages, r** | **.064** |
| Median of the study averages, r | .022 |
| Average over all 2,457 pairs, r | .059 |
| Lowest study average, r | −.131 |
| Highest study average, r | .774 |
| Studies at or above the published average (.126) | 8 of 35 |
| Studies at or above the line for "reliable" (.30) | 2 of 35 |

**What it means:**

- The average study gives **r = .064**. That is far below the .30 line for
  "reliable", and lower than the published overall average of .126. The deck
  said to expect small values well under .30. That is what I see.
- Only **2 of 35** studies reach .30. Both are small: Lee & Morewedge (2021,
  Study 1a) has r = .774 from 3 questions and 194 people; Röseler (2016b) has
  r = .494 from 4 questions and 77 people.
- **5 studies cannot be checked at all**: Bahník & Strack (2016, Study 2),
  Harris et al. (2019, Experiment 1 and 2) and Lee & Morewedge (2021,
  Study 3b and 6b). Each asked two questions to separate groups, so no person
  answered both questions.
- Compare with the published numbers: overall average **r = .126**; line for
  "reliable" **.30**. My simple average is lower than .126, as the deck
  warned: single studies vary a lot, and an overall average is not a target
  to hit.

**The figure:** `out/fig_reliability.png` — one bar per study, sorted. The
dashed lines are .126 (published average) and .30 (reliable).

**Files this made:**

- `out/reliability_by_study.csv` — one row per study (40 rows)
- `out/reliability_pairs.csv` — one row per question pair (2,457 rows)
- `out/reliability_summary.txt` — the numbers above
- `out/fig_reliability.png` — the figure

---

## Part B — Your one-page plan (example)

**The words in this plan, in plain English:**

- **Simulation (Part A):** a test on a computer. No real people. I give each made-up person a known amount of bias. Then I check if the OpAQ scores find it.
- **Recovery:** how well the score finds the bias I set. 1 = it finds it fully. 0 = it finds nothing.
- **24 questions per person:** the longest test in the simulation. I test with 1, 3, 6, 12 and 24 questions. More questions should give a better answer.
- **The model (Part B):** a small computer program. It learns from examples. It looks at the study details and a person's answers on some questions. Then it makes one guess about a new question: is this person in the top third of people that anchors pull the most? The top third means the 1 in 3 people whose answers moved the most toward the anchor.
- **AUC:** the model's score. It runs from 0 to 1. .50 is random guessing. 1.00 is always right. Your prediction is about .55: a very small edge.
- **Baseline:** the simple guess the model must beat. There are two. (1) The biggest group: always guess the answer that is more common. (2) One single question: guess the answer from one earlier answer alone.
- **Robustness:** I run the check again in other ways. It should give the same answer (r below .30) for all 4 scores and each study type. The 4 scores are the 4 published ways to score an answer.
- **Study type:** where and how the study ran. The main types are online, lab and class.

**Name:** [your name]  **Week:** 1  **Date:** [date]

**The question:** Can the published OpAQ designs detect a stable bias at all?

**Done this week:** I ran the reliability check on the clean file. My number:
average r = .064 (35 studies, 2,457 pairs).

**My three predictions (written before I run the tests):**

1. **Test 1 — Part A, the simulation.** Recovery stays near zero, even with 24
   questions per person.
   - Why: the published r is .126, far below .30. If the scores do not hold
     together, recovery should stay low.
   - What would change my mind: recovery climbing clearly as the number of
     questions goes up (1 → 3 → 6 → 12 → 24).
2. **Test 2 — Part B, the model.** AUC ≈ .55 on new questions. Random is .50.
   I will compare with two baselines: the biggest group, and one single
   question.
   - Why: my reliability check gives r = .064. Weak links should give a model
     only a small edge.
   - What would change my mind: AUC clearly above .60.
3. **Test 3 — robustness.** r stays below .30 for all 4 scores (the four
   published ways to score an answer) and for each study type (online, lab,
   class).
   - Why: the published values for the 4 scores run from .107 to .164.
   - What would change my mind: any score or study type where r reaches .30.

**Done when:** I can explain r = .126 to a friend without notes, and I have
saved one figure and 200 words.

---

## Part C — The 200-word summary (example)

**Week 1: the reliability check**

This week I ran the reliability check on the clean OpAQ file (69,034 rows).
The question was simple: if I know how a person answered one question, can I
guess their answer on another? I kept the 40 studies with two or more scored
questions. For each study, I made one row per person and one column per
question. Two studies gave the same person the same question twice, in 590
answers. I averaged those rows first. Then I correlated every pair of
questions (2,457 pairs).

Five studies could not be checked, because nobody answered both questions.
The other 35 gave an average r of .064. The median is .022, and the average
over all pairs is .059. Study values run from −.131 to .774. Only 2 of the 35
studies reach .30, the line for "reliable". 8 are above the published average
of .126.

So the published scores do not hold together well. My average, .064, is even
lower than the published .126, and far below .30. The slides said not to
expect to hit .126, because single studies vary a lot. That is what I see.
Next week I will start Part A, the simulation.

---

## "Done when": how to explain r = .126 to a friend

- **r** (a correlation) tells you how strongly two things move together. It
  runs from −1 to +1. 0 means no link.
- The published OpAQ studies average **r = .126** between their questions. So
  if you know how a person answered one question, it tells you almost nothing
  about how they will answer the next one.
- For a score to count as **reliable**, r should be about **.30** or more.
  .126 is far below that.
- That gap is the problem your project asks about: can these studies detect a
  stable bias at all?

---

## Your turn

Read `scripts/reliability_check.py`. The comments explain each step. Then
change one thing and run it again:

- **Another score:** run `python3 scripts/reliability_check.py restr_score`
  (the restricted score, cut off at 0 and 1). You should get r = **.098**; 4 of
  the 35 studies reach .30. The files get the suffix `_restr_score`.
- **A bigger pair rule:** open the script, change `MIN_PEOPLE = 10` to
  `MIN_PEOPLE = 400`, and run it again. Now a pair counts only when at least
  400 people answered both questions. You should get 7 studies, 143 pairs and
  r = **−.002**. The big studies alone show no link at all. Put `MIN_PEOPLE`
  back to 10 when you are done.

That is how you learn what the number depends on.
