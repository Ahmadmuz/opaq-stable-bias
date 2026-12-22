"""Week 2, Part A: the simulation. Can the OpAQ scores find a bias I set?

No real people and no real answers are used. I take the OpAQ question design
from the clean file: the real anchor and the real true value of each question,
from the 40 studies with 2 or more scored questions.

HOW A PRETEND PERSON ANSWERS ONE QUESTION
  * Every person has a true bias b, the same on every question: b = the
    planted bias. b is drawn from Normal(0, PULL_SD), so some people are easy
    to pull and some are not.
  * The pull on one answer is p = b + u + e, cut to 0..1. u is a small
    personal noise (PERSON_BIAS_SD, the same on every question). e is fresh
    noise on each answer (NOISE_SD). 0 = the answer stays on the true value.
    1 = the answer lands on the anchor.
  * The guess is placed on the straight line from the true value to the
    anchor:    estimate = true + p * (anchor - true).
    A high anchor gives estimate >= true. A low anchor gives estimate <= true.

THE FOUR SCORES, AS OPAQ DEFINES THEM (data/analysis_script.R)
    adjustment    = estimate - anchor
    absadjustment = |estimate - anchor|
    score         = (estimate - anchor) / (true - anchor)
    restr_score   = score, cut off at 0 and 1
  No score is changed and no sign is flipped. The four are the same numbers
  that the clean file holds in its four columns.

  On this simulation, every score is an exact function of the pull p:
    score         = 1 - p                      (1 = on the true value,
                                                0 = on the anchor)
    restr_score   = 1 - p                      (same, because p is in 0..1)
    adjustment    = (1 - p) * (true - anchor)  (size in the units of the
                                                question; sign = anchor side)
    absadjustment = (1 - p) * |true - anchor|  (always >= 0)
  So all four carry the same information about p. In this simulation
  adjustment and absadjustment look the same when two people's questions
  have the same gap size; across a mix of gaps, adjustment carries the sign
  of the anchor side and absadjustment does not. That is a property of the
  OpAQ scores, not an error in this script.

HOW EVERYTHING IS MEASURED
  * Each pretend person gets n questions from ONE study, drawn without
    replacement. n = 1, 3, 6, 12, 24. Only studies with enough questions
    are used for each n.
  * I run N_PEOPLE people in each of N_DRAW random draws and average.
  * True value = the planted bias b. That is the number I set. It does NOT
    contain the noise and does NOT contain the score.
  * Measured pull for a score = the person's mean of (1 - score / gap),
    where gap = |true - anchor|; for the adjustment-based scores the size
    of the adjustment is divided by the gap of that question, so people
    who answered big-gap questions are on the same page as people who
    answered small-gap questions. Higher = pulled more.
  * Recovery = r across people between b and measured pull. r = 0 means the
    score finds no bias; r = 1 means it finds it perfectly.
    r_all_people uses the 1,000 people. r_new_half uses the second half of
    the people only (people the scorer never saw).
  * With the noise set small against the bias (PULL_SD = 0.40,
    PERSON_BIAS_SD = 0.05, NOISE_SD = 0.20), recovery should be high even
    at n = 1 and grow toward 1 as n grows. If recovery were near zero with
    a strong bias, the scores would be tracking noise, not the bias.
  * The zero-bias control (`python3 scripts/sim_recovery.py 0.0`) sets b = 0
    for everyone. The true value is then the same for every person, so r
    has no meaning. The control reports the spread (SD) of the measured
    pull across people. With b = 0 the only thing left is noise, so the
    spread should fall as n grows; that is the "no bias to find" case.

Run from the project root:

    PYTHONPATH=/tmp/pylib python3 scripts/sim_recovery.py
    PYTHONPATH=/tmp/pylib python3 scripts/sim_recovery.py 0.0   # zero-bias control

Writes (out/):
    sim_recovery.csv          one row per score x n
    sim_recovery_summary.txt  the numbers to quote
    fig_sim_recovery.png      recovery vs n for the 4 scores
    (zero control files get the suffix _zero)
"""
import csv
import math
import os
import random
import sys

SRC = "out/opaq_clean.csv"
OUT_DIR = "out"
SCORES = ("score", "restr_score", "adjustment", "absadjustment")
N_LIST = (1, 3, 6, 12, 24)
N_PEOPLE = 1000      # pretend people per draw
N_DRAW = 10          # random draws per setting, averaged
PULL_SD = 0.40       # spread of the planted bias b
PERSON_BIAS_SD = 0.05  # personal noise u, the same on every question
NOISE_SD = 0.20      # fresh noise e on each answer
SEED = 20261220
INK = "#1a1a1d"
GRID = "#e5eaf1"
MARK = ("o", "s", "^", "D")
COLOR = ("#3b6fb6", "#8a6d1f", "#3d8b6e", "#8a4b8a")
LABEL = {"score": "score", "restr_score": "restr_score (cut 0-1)",
         "adjustment": "adjustment", "absadjustment": "absadjustment"}


def load_designs(path):
    """Study -> list of (anchor, true) for each scored question (positive)."""
    seen = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a, t = float(r["anchor"]), float(r["true_value"])
            if a == t or a <= 0 or t <= 0:
                continue
            seen.setdefault(r["reference_short"], {})
            seen[r["reference_short"]].setdefault(r["anchoring_item"], (a, t))
    assert sum(len(v) for v in seen.values()) > 0 and len(seen) >= 40
    multi = {s: list(qs.values()) for s, qs in seen.items() if len(qs) >= 2}
    assert len(multi) == 40, len(multi)  # same 40 studies as the Week 1 check
    return multi


def corr(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def mean(vs):
    return sum(vs) / len(vs)


def opaq_scores(est, a, t):
    """The four OpAQ scores for one answer (definitions from the R script)."""
    score = (est - a) / (t - a)
    return {
        "score": score,
        "restr_score": min(1.0, max(0.0, score)),
        "adjustment": est - a,
        "absadjustment": abs(est - a),
    }


def simulate(study_q, n_q, pull_sd, rng):
    """One random draw of N_PEOPLE.

    Each person: planted bias b, then n questions from one study.
    Each answer: p = clamp(b + u + e, 0, 1), est = true + p*(anchor-true).
    The four scores are built exactly as OpAQ defines them. No sign flips.
    Measured pull per score = mean over the person's questions of the
    pull-equivalent of that score:
        score, restr_score : 1 - score           (score = 1 - p)
        adjustment         : 1 - adj / (true - anchor)   (= p)
        absadjustment      : 1 - |adj| / |true - anchor| (= p)
    Returns {score: (r_all, r_new_half, spread)}. spread = SD of measured
    pull across people.
    """
    big = [s for s, qs in study_q.items() if len(qs) >= n_q]
    truth, meas = [], {sc: [] for sc in SCORES}
    for _ in range(N_PEOPLE):
        qs = rng.sample(study_q[rng.choice(big)], n_q)
        b = rng.gauss(0, pull_sd)
        u = rng.gauss(0, PERSON_BIAS_SD)
        acc = {sc: 0.0 for sc in SCORES}
        for a, t in qs:
            gap = a - t                         # >0 high anchor, <0 low anchor
            p = max(0.0, min(1.0, b + u + rng.gauss(0, NOISE_SD)))
            est = t + p * gap
            sc = opaq_scores(est, a, t)
            acc["score"] += 1.0 - sc["score"]
            acc["restr_score"] += 1.0 - sc["restr_score"]
            acc["adjustment"] += 1.0 - sc["adjustment"] / (-gap)
            acc["absadjustment"] += 1.0 - sc["absadjustment"] / abs(gap)
        truth.append(b)                        # the planted bias is the truth
        for name in SCORES:
            meas[name].append(acc[name] / n_q)
    half = N_PEOPLE // 2
    out = {}
    for name in SCORES:
        ys = meas[name]
        m = mean(ys)
        sd = math.sqrt(sum((y - m) ** 2 for y in ys) / len(ys))
        out[name] = (corr(truth, ys), corr(truth[half:], ys[half:]), sd)
    return out


def make_figure(rows, stem):
    """Recovery vs n, one line per score."""
    png = stem + ".png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MultipleLocator
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for i, sc in enumerate(SCORES):
        ys = [next(r[2] for r in rows if r[0] == n and r[1] == sc)
              for n in N_LIST]
        ax.plot(N_LIST, ys, marker=MARK[i], linewidth=2, markersize=6,
                color=COLOR[i], label=LABEL[sc])
    ax.xaxis.set_major_locator(MultipleLocator(3))
    ax.set_xticks(N_LIST)
    ax.set_xticklabels([str(n) for n in N_LIST])
    ax.set_xlabel("Questions per person (n)", color=INK)
    ax.set_ylabel("Recovery: r (true pull vs measured pull)", color=INK)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Part A simulation: can the scores find a bias I set?",
                 color=INK, loc="left", fontsize=12)
    ax.grid(True, color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def main():
    pull_sd = float(sys.argv[1]) if len(sys.argv) > 1 else PULL_SD
    tag = "zero" if pull_sd == 0 else ""
    sfx = "_" + tag if tag else ""
    rng = random.Random(SEED)
    study_q = load_designs(SRC)
    n_studies = {n: sum(1 for qs in study_q.values() if len(qs) >= n)
                 for n in N_LIST}
    print(f"designs: {len(study_q)} studies with 2+ questions")
    print("studies with enough questions for n:", n_studies)
    rows = []
    spreads = {sc: [] for sc in SCORES}
    for n_q in N_LIST:
        draws = [simulate(study_q, n_q, pull_sd, rng) for _ in range(N_DRAW)]
        for sc in SCORES:
            rs = [d[sc][0] for d in draws if d[sc][0] is not None]
            r_new = [d[sc][1] for d in draws if d[sc][1] is not None]
            rows.append((n_q, sc, round(mean(rs), 4) if rs else None,
                         round(mean(r_new), 4) if r_new else None))
            spreads[sc].append((n_q, mean([d[sc][2] for d in draws])))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = f"{OUT_DIR}/sim_recovery{sfx}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n_questions", "score", "r_all_people", "r_new_half"])
        w.writerows([(n, sc, "" if r is None else r, "" if rn is None else rn)
                     for (n, sc, r, rn) in rows])
    lines = [f"Part A simulation - {SRC} - planted bias SD = {pull_sd}",
             f"People per draw: {N_PEOPLE:,}; draws averaged: {N_DRAW}"]
    if pull_sd == 0:
        lines += [
            "Zero-bias control: b = 0 for everyone.",
            "The true value is the same for every person, so r has no meaning.",
            "SD measured pull = spread of the measured pull across people.",
            "Only noise is left, so it should fall as n grows.",
            "",
            "n   " + "  ".join(f"{sc:>16}" for sc in SCORES)]
        for i, n_q in enumerate(N_LIST):
            lines.append(f"{n_q:2d}  " + "  ".join(
                f"{spreads[sc][i][1]:16.3f}" for sc in SCORES))
    else:
        lines += [
            "Recovery = r between the planted bias b and the measured pull",
            "(higher = the score finds the bias I set)",
            "",
            "n   " + "  ".join(f"{sc:>16}" for sc in SCORES)]
        for n_q in N_LIST:
            vals = {sc: r for (n, sc, r, _) in rows if n == n_q}
            lines.append(f"{n_q:2d}  " + "  ".join(
                f"{vals[sc]:16.3f}" for sc in SCORES))
        lines += ["",
                  "Note: the four OpAQ scores are built as OpAQ defines them,",
                  "with no sign flipped."]
    text = "\n".join(lines) + "\n"
    summary = f"{OUT_DIR}/sim_recovery{sfx}_summary.txt"
    with open(summary, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text + f"\nwrote {out} and {summary}")
    try:
        fig = make_figure(rows, f"{OUT_DIR}/fig_sim_recovery{sfx}")
        print("Figure:", fig or "not drawn (matplotlib is missing)")
    except Exception as e:  # keep the numbers even if the figure fails
        print("Figure not drawn:", e)
    return rows


if __name__ == "__main__":
    main()
