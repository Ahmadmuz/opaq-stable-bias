"""Week 2, Part B: a small model on the real OpAQ data.

Question: can a logistic regression guess who is in the top third of pull on
a question, using the question facts and the person's own answers on their
OTHER questions?

ONE ROW = ONE PERSON ON ONE QUESTION
  * Read out/opaq_clean.csv. Drop the 181 rows with outlier = 1 (keep NA).
  * Collapse repeat answers of the same person on the same question (mean).
  * Keep people who answered 2 or more scored questions: 8,522 people in
    35 studies, 351 questions. Every question has at least 10 such people
    (smallest: 15), so the top-third label is stable enough to use.
  * Pull per score (0 = stayed on the true value, 1 = on the anchor):
        score         : 1 - score
        restr_score   : 1 - restr_score
        adjustment    : 1 - adjustment / (true - anchor)
        absadjustment : 1 - absadjustment / |true - anchor|
    (score and adjustment give the same pull once the gap is divided out.)
  * Label for a row = 1 when the person is in the top third of pull on that
    question, else 0. The top third is counted inside the question, over the
    kept people (those who answered 2+ questions). It is the round(n/3)
    people with the largest pull on the question. Ties at the cut are split
    at random with a fixed seed, because the data cannot tell tied people
    apart (this only matters for restr_score, where many people tie at
    pull 0). About 1 in 3 rows is 1.

FEATURES
  * Question and study facts: where the anchor sits among the question's
    anchors (0 = lowest, 1 = highest, 0.5 = only one anchor), the signed log
    of the relative gap (anchor - true) / |true|, log10(|true| + 1), and
    one-hot study-detail columns (experiment_type, incentive, direction,
    comparative_question, stimulitype, sampletype, scaletype, anchortype,
    tasktype, published).
  * The person's other answers: mean pull rank (0..1 inside each question)
    on their other questions from the training folds; how many; a flag when
    they have none. Rank, not raw pull, keeps the extreme scores from
    tiny-gap questions (score can reach the millions) from blowing up the
    feature.
  * Never a feature: estimate, adjustment, absadjustment, score, restr_score
    of the target row; row_id; participant_id; anchoring_item; study name.

SPLIT BY QUESTION, 5 FOLDS (nothing leaks)
  * Each question (study + anchoring_item) is in one fold only. Train on the
    rows of 4 folds, test on the 5th, then pool the 5 test-fold guesses.
  * Inside each fold the "other answers" feature is built again: a test row
    uses only the person's answers on training-fold questions; a training
    row leaves out the target question itself.
  * The test fold is never used to choose anything.

MODEL
  * Logistic regression, written here in numpy (scikit-learn is not
    installed): iterative reweighted least squares, ridge penalty
    RIDGE = 1.0, inputs standardised on the training rows. No random
    forest: with a weak link (Week 1 r = .064) it memorises noise, and it
    is harder to explain.

SCORE AND BASELINES
  * AUC: chance that a random top-third row gets a higher guess than a
    random other row. .50 = coin flip.
  * 95% CI: bootstrap over questions (1,000 resamples), not over rows,
    because people who answered the same question are not independent.
  * Baselines: majority class (always "not top third": accuracy = its share
    of the rows, AUC .50) and one item (the pull rank on ONE other training
    question). Random guess = .50.
  * Model minus one item: the same question resamples give a paired 95% CI
    for AUC(model) - AUC(one item). An interval that includes 0 means the
    model is not clearly better than one earlier answer.
  * Prediction: AUC about .55. .60 or more would change the plan's mind.

ROBUSTNESS
  * 4 scores: the whole run again for each score.
  * Study types that have rows: 1 online, 2 lab, 3 class. The OpAQ file has
    no field (4) or mixed (5) rows at all, so they are reported as "no rows".

Run from the project root:

    PYTHONPATH=/tmp/pylib python3 scripts/partb_model.py

Writes (out/):
    partb_results.csv    one row per subset (all / online / lab / class) x score
    partb_summary.txt    the numbers to quote
    fig_partb.png        AUC by score and by study type
"""
import csv
import math
import os
import random
import zlib
from collections import Counter, defaultdict

import numpy as np

SRC = "out/opaq_clean.csv"
OUT_DIR = "out"
SCORES = ("score", "restr_score", "adjustment", "absadjustment")
TYPE_LABEL = {"1": "online", "2": "lab", "3": "class"}
CAT_COLS = ("experiment_type", "incentive", "direction", "comparative_question",
            "stimulitype", "sampletype", "scaletype", "anchortype",
            "tasktype", "published")
N_FOLDS = 5
N_BOOT = 1000
SEED = 20261220
MIN_PEOPLE = 10      # a question needs at least this many people
RIDGE = 1.0          # L2 penalty on the standardised inputs
INK = "#1a1a1d"
SOFT = "#5c5c66"
ACCENT = "#5e774e"
GRID = "#e5e9e3"
LABEL = {"score": "score", "restr_score": "restr_score (cut 0-1)",
         "adjustment": "adjustment", "absadjustment": "absadjustment"}


def load_rows(path):
    """Clean rows, with the authors' flagged outliers (outlier = 1) dropped."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["outlier"] == "1":
                continue
            rows.append(r)
    assert len(rows) == 68_853, len(rows)
    return rows


def row_pulls(r):
    """The pull of one answer, one number per OpAQ score (higher = pulled)."""
    a, t, e = float(r["anchor"]), float(r["true_value"]), float(r["estimate"])
    gap = t - a                        # not 0: clean_opaq.py drops anchor == true
    return {
        "score": 1.0 - float(r["score"]),
        "restr_score": 1.0 - float(r["restr_score"]),
        "adjustment": 1.0 - (e - a) / gap,
        "absadjustment": 1.0 - abs(e - a) / abs(gap),
    }


def build_cells(rows):
    """One record per person x question, for people with 2+ scored questions."""
    q_anchors = defaultdict(set)
    by_person = defaultdict(list)
    for r in rows:
        st, pid, it = r["reference_short"], r["participant_id"], r["anchoring_item"]
        q_anchors[(st, it)].add(float(r["anchor"]))
        by_person[(st, pid)].append(r)

    cells = []
    for (st, pid), rs in sorted(by_person.items()):
        by_item = defaultdict(list)
        for r in rs:
            by_item[r["anchoring_item"]].append(r)
        if len(by_item) < 2:
            continue
        for it in sorted(by_item):
            rr = by_item[it]
            a = sum(float(x["anchor"]) for x in rr) / len(rr)
            t = sum(float(x["true_value"]) for x in rr) / len(rr)
            vs = sorted(q_anchors[(st, it)])
            pos = (a - vs[0]) / (vs[-1] - vs[0]) if vs[-1] > vs[0] else 0.5
            ps = [row_pulls(x) for x in rr]
            pulls = {s: sum(p[s] for p in ps) / len(ps) for s in SCORES}
            g = (a - t) / abs(t) if t != 0 else 0.0
            cells.append({
                "study": st, "person": pid, "item": it, "question": (st, it),
                "pulls": pulls,
                "gap_slog": math.copysign(math.log1p(abs(g)), g),
                "log_true": math.log10(abs(t) + 1.0),
                "anchor_pos": pos,
                "type": rr[0]["experiment_type"],
                "raw": {c: rr[0][c] for c in CAT_COLS},
            })
    return cells


def top_third(cells, score):
    """Label 1 = top third of pull on the question; also the 0..1 pull rank.

    Top third = round(n/3) people with the largest pull. Ties at the cut are
    split at random with a seed fixed per question, so the split is the same
    on every run and never looks at the data around it.
    """
    n = len(cells)
    y = np.zeros(n)
    rank = np.zeros(n)
    by_q = defaultdict(list)
    for i, c in enumerate(cells):
        by_q[c["question"]].append(i)
    for q, idx in by_q.items():
        vals = np.array([cells[i]["pulls"][score] for i in idx], dtype=float)
        m = len(idx)
        k = max(1, int(round(m / 3.0)))
        tie_seed = SEED ^ (zlib.crc32((q[0] + "\x1f" + q[1]).encode("utf-8"))
                           & 0xFFFFFFFF)
        tie_rng = random.Random(tie_seed)
        jitter = [tie_rng.random() for _ in range(m)]
        order = sorted(range(m), key=lambda j: (-vals[j], jitter[j]))
        for j in order[:k]:
            y[idx[j]] = 1.0
        # rank inside the question (ascending, ties share the average rank)
        _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
        end = np.cumsum(counts).astype(float)
        avg = (end - counts + 1.0 + end) / 2.0
        rr = (avg[inv] - 1.0) / (m - 1.0) if m > 1 else np.full(m, 0.5)
        for j, i in enumerate(idx):
            rank[i] = rr[j]
    assert 0.32 <= y.mean() <= 0.35, y.mean()
    return y, rank


def base_matrix(cells):
    """Question and study facts, one column per dummy or number."""
    cols = []
    for c in CAT_COLS:
        levels = sorted({str(cell["raw"][c]) for cell in cells})
        for lv in levels:
            cols.append(np.array([1.0 if str(cell["raw"][c]) == lv else 0.0
                                  for cell in cells]))
    for key in ("gap_slog", "log_true", "anchor_pos"):
        cols.append(np.array([cell[key] for cell in cells], dtype=float))
    return np.column_stack(cols)


def auc(y, s):
    """AUC with ties counted as half a win. None when one class is missing."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ys, ss = y[order], s[order]
    change = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    starts = change
    ends = np.r_[change[1:], len(ss)] - 1
    avg = (starts + ends + 2.0) / 2.0          # 1-based average rank per tie group
    ranks = np.repeat(avg, ends - starts + 1)
    return float((ranks[ys == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fit_logistic(X, y, lam=RIDGE, iters=50):
    """Logistic regression by IRLS with a ridge penalty. Returns weights."""
    n, d = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    pen = np.eye(d + 1) * lam
    pen[0, 0] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -35.0, 35.0)))
        weight = p * (1.0 - p)
        grad = Xb.T @ (y - p) - pen @ w
        hess = (Xb * weight[:, None]).T @ Xb + pen
        step = np.linalg.solve(hess, grad)
        w = w + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return w


def predict(X, w):
    z = np.clip(np.hstack([np.ones((len(X), 1)), X]) @ w, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def other_features(rank, by_person, questions, fold_of, test_fold):
    """Per person: pull rank on their other TRAINING-fold questions only.

    A test row uses all of the person's training-fold questions. A training
    row leaves out the target question itself. The one-item baseline is the
    rank on the first of those other questions by name (0.5 when none).
    """
    n = len(rank)
    other_mean = np.zeros(n)
    other_count = np.zeros(n)
    other_missing = np.zeros(n)
    one_item = np.full(n, 0.5)
    for idx in by_person.values():
        train = [i for i in idx if fold_of[i] != test_fold]
        test = [i for i in idx if fold_of[i] == test_fold]
        total = sum(rank[i] for i in train)
        k = len(train)
        for i in train:
            c = k - 1
            other_count[i] = c
            if c > 0:
                other_mean[i] = (total - rank[i]) / c
            else:
                other_missing[i] = 1.0
        for i in test:
            other_count[i] = k
            if k > 0:
                other_mean[i] = total / k
                one_item[i] = rank[min(train, key=lambda j: questions[j])]
            else:
                other_missing[i] = 1.0
    return other_mean, other_count, other_missing, one_item


def bootstrap_ci(y, pred, one_item, qid, n_boot=N_BOOT, seed=SEED):
    """95% CI for the AUC and for AUC(model) - AUC(one item).

    Whole questions are resampled with replacement. The same resample is used
    for both AUCs, so the difference is a paired comparison.
    """
    rng = random.Random(seed)
    keys = sorted(set(qid))
    groups = defaultdict(list)
    for i, q in enumerate(qid):
        groups[q].append(i)
    groups = {q: np.array(v, dtype=int) for q, v in groups.items()}
    vals, diffs = [], []
    for _ in range(n_boot):
        pick = rng.choices(keys, k=len(keys))
        idx = np.concatenate([groups[q] for q in pick])
        a = auc(y[idx], pred[idx])
        b = auc(y[idx], one_item[idx])
        if a is not None and b is not None:
            vals.append(a)
            diffs.append(a - b)
    vals.sort()
    diffs.sort()
    m, md = len(vals), len(diffs)
    return (vals[int(0.025 * (m - 1))], vals[int(0.975 * (m - 1))],
            diffs[int(0.025 * (md - 1))], diffs[int(0.975 * (md - 1))])


def run_subset(cells, score, subset):
    """5-fold-by-question run for one score and one set of rows."""
    n = len(cells)
    y, rank = top_third(cells, score)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    assert len(qs) >= N_FOLDS, len(qs)
    rng = random.Random(SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])

    qid = np.array([q[0] + "\x1f" + q[1] for q in questions])
    Xb = base_matrix(cells)
    by_person = defaultdict(list)
    for i, c in enumerate(cells):
        by_person[(c["study"], c["person"])].append(i)

    pred = np.zeros(n)
    one_item = np.full(n, 0.5)
    fold_aucs = []
    for f in range(N_FOLDS):
        te = fold_of == f
        tr = ~te
        om, oc, omiss, oi = other_features(rank, by_person, questions, fold_of, f)
        X = np.column_stack([Xb, om, oc, omiss])
        Xtr, Xte = X[tr], X[te]
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0)
        keep = sd > 1e-12
        Xtr_s = np.zeros_like(Xtr)
        Xte_s = np.zeros_like(Xte)
        Xtr_s[:, keep] = (Xtr[:, keep] - mu[keep]) / sd[keep]
        Xte_s[:, keep] = (Xte[:, keep] - mu[keep]) / sd[keep]
        w = fit_logistic(Xtr_s, y[tr])
        pred[te] = predict(Xte_s, w)
        one_item[te] = oi[te]
        fold_aucs.append(auc(y[te], pred[te]))

    auc_all = auc(y, pred)
    auc_one = auc(y, one_item)
    ci_low, ci_high, diff_low, diff_high = bootstrap_ci(y, pred, one_item, qid)
    pos_share = float(y.mean())
    return {
        "subset": subset, "score": score,
        "rows": n, "people": len(by_person), "studies": len({c["study"] for c in cells}),
        "questions": len(qs), "top_third_share": pos_share,
        "auc": auc_all, "ci_low": ci_low, "ci_high": ci_high,
        "auc_one_item": auc_one,
        "auc_minus_one_item": auc_all - auc_one,
        "diff_low": diff_low, "diff_high": diff_high,
        "majority_accuracy": max(pos_share, 1.0 - pos_share),
        "fold_aucs": fold_aucs,
    }


def make_figure(all_rows, type_rows, stem):
    """Left: AUC by score. Right: AUC by study type (score column)."""
    png = stem + ".png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    panels = [
        (axes[0], all_rows, [LABEL[r["score"]] for r in all_rows],
         "4 scores, all studies"),
        (axes[1], type_rows,
         [f"{r['subset']}\n{r['questions']} questions, {r['rows']:,} rows"
          for r in type_rows], "study type (score column)"),
    ]
    lows, highs = [], []
    for ax, rows, labels, title in panels:
        xs = np.arange(len(rows))
        for i, r in enumerate(rows):
            ax.errorbar(xs[i], r["auc"],
                        yerr=[[r["auc"] - r["ci_low"]], [r["ci_high"] - r["auc"]]],
                        fmt="o", color=ACCENT, ecolor=INK, elinewidth=1.4,
                        capsize=5, markersize=7, zorder=3)
            ax.annotate(f"{r['auc']:.3f}", (xs[i], r["ci_high"]), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=9,
                        color=INK)
            lows += [r["ci_low"], r["auc_one_item"]]
            highs += [r["ci_high"], r["auc_one_item"]]
        ax.scatter(xs, [r["auc_one_item"] for r in rows], marker="x", s=55,
                   color=SOFT, zorder=4)
        ax.axhline(0.50, color=INK, linewidth=0.9, zorder=1)
        ax.axhline(0.55, color=SOFT, linestyle=":", linewidth=1.3, zorder=1)
        ax.axhline(0.60, color=ACCENT, linestyle="--", linewidth=1.4, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.5, color=INK)
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=SOFT, labelsize=8.5)
    axes[0].set_ylabel("AUC  (.50 = coin flip, 1.0 = always right)", color=INK)
    axes[0].set_ylim(max(0.38, min(0.485, min(lows) - 0.02)),
                     min(0.80, max(0.63, max(highs) + 0.03)))
    handles = [
        Line2D([0], [0], color=INK, linewidth=0.9,
               label=".50: random guess (also majority class)"),
        Line2D([0], [0], color=SOFT, linestyle=":", linewidth=1.3,
               label=".55: prediction"),
        Line2D([0], [0], color=ACCENT, linestyle="--", linewidth=1.4,
               label=".60: would change my mind"),
        Line2D([0], [0], marker="x", color=SOFT, linestyle="none",
               markersize=7, label="one-item baseline"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=8.5)
    fig.suptitle("Part B: can a model guess who is in the top third on a new question?",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.10, 1, 0.96))
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def diff_txt(r):
    """AUC(model) - AUC(one item) with its paired 95% CI, as text."""
    return (f"{r['auc_minus_one_item']:+.3f} "
            f"[{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]")


def main():
    rows = load_rows(SRC)
    cells = build_cells(rows)
    people = {(c["study"], c["person"]) for c in cells}
    studies = {c["study"] for c in cells}
    questions = {c["question"] for c in cells}
    assert (len(cells), len(people), len(studies), len(questions)) == \
        (60_343, 8_522, 35, 351), (len(cells), len(people), len(studies), len(questions))
    sizes = Counter(c["question"] for c in cells)
    assert min(sizes.values()) >= MIN_PEOPLE, min(sizes.values())
    print(f"rows kept: {len(cells):,}  people: {len(people):,}  "
          f"studies: {len(studies)}  questions: {len(questions)}")
    print(f"questions: {len(questions)} (smallest has {min(sizes.values())} people)")

    results = []
    for sc in SCORES:
        r = run_subset(cells, sc, "all")
        assert r is not None
        results.append(r)
        print(f"  all / {sc:<13} AUC {r['auc']:.3f} "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] "
              f"one-item {r['auc_one_item']:.3f}")
    for t in ("1", "2", "3"):
        sub = [c for c in cells if c["type"] == t]
        if not sub:
            continue
        for sc in SCORES:
            r = run_subset(sub, sc, TYPE_LABEL[t])
            results.append(r)
            print(f"  {TYPE_LABEL[t]:<5}/ {sc:<13} AUC {r['auc']:.3f} "
                  f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] "
                  f"one-item {r['auc_one_item']:.3f}")
    # field (4) and mixed (5) have no rows at all in the OpAQ file.

    os.makedirs(OUT_DIR, exist_ok=True)
    out_csv = f"{OUT_DIR}/partb_results.csv"
    cols = ["subset", "score", "rows", "people", "studies", "questions",
            "top_third_share", "auc", "ci_low", "ci_high", "auc_one_item",
            "auc_minus_one_item", "diff_low", "diff_high",
            "majority_accuracy", "fold_aucs"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            w.writerow([
                r["subset"], r["score"], r["rows"], r["people"], r["studies"],
                r["questions"], f"{r['top_third_share']:.4f}",
                f"{r['auc']:.4f}", f"{r['ci_low']:.4f}", f"{r['ci_high']:.4f}",
                f"{r['auc_one_item']:.4f}", f"{r['auc_minus_one_item']:+.4f}",
                f"{r['diff_low']:+.4f}", f"{r['diff_high']:+.4f}",
                f"{r['majority_accuracy']:.4f}",
                " ".join(f"{a:.4f}" for a in r["fold_aucs"]),
            ])

    main_row = next(r for r in results if r["subset"] == "all" and r["score"] == "score")
    lines = [
        f"Part B model - {SRC}",
        "Model: logistic regression (numpy), ridge = 1.0; 5 folds by QUESTION",
        f"Rows: {main_row['rows']:,} person-question rows from "
        f"{main_row['people']:,} people, {main_row['studies']} studies, "
        f"{main_row['questions']} questions",
        "Kept: people with 2+ scored questions; outlier = 1 rows dropped (181)",
        "Label: 1 if the person is in the top third of pull on that question",
        "       (pull = 1 - score; higher = pulled more to the anchor)",
        "       Top third = round(n/3) people inside the question, over the kept",
        "       people (2+ scored questions); ties at the cut split by a fixed seed",
        "Features: question facts + the person's pull rank on their OTHER",
        "       training-fold questions (mean, count, missing flag).",
        "       The target answer is never a feature.",
        "",
        "MAIN RESULT - score column, all studies",
        f"  AUC, pooled test folds : {main_row['auc']:.3f}   "
        f"95% CI [{main_row['ci_low']:.3f}, {main_row['ci_high']:.3f}]   <- headline",
        "  AUC by fold            : " + " ".join(f"{a:.3f}" for a in main_row["fold_aucs"]),
        "  Prediction             : about .55",
        f"  One-item baseline AUC  : {main_row['auc_one_item']:.3f}",
        f"  Model minus one item   : {diff_txt(main_row)}   (paired question bootstrap)",
        f"  Majority class (always \"not top third\"): "
        f"{main_row['majority_accuracy'] * 100:.1f}% of rows, "
        f"accuracy {main_row['majority_accuracy']:.3f}, AUC 0.500",
        "  Random guess AUC       : 0.500",
        "",
        "ALL STUDIES - 4 scores",
    ]
    for r in results:
        if r["subset"] == "all":
            lines.append(
                f"  {r['score']:<13} rows {r['rows']:>6,}  AUC {r['auc']:.3f} "
                f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
                f"one-item {r['auc_one_item']:.3f}  "
                f"minus one-item {diff_txt(r)}")
    lines += ["", "STUDY TYPES - score column"]
    for r in results:
        if r["score"] == "score" and r["subset"] != "all":
            lines.append(
                f"  {r['subset']:<6} rows {r['rows']:>6,}  questions {r['questions']:>3}  "
                f"AUC {r['auc']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
                f"one-item {r['auc_one_item']:.3f}  "
                f"minus one-item {diff_txt(r)}")
    lines += [
        "  field  no rows in the clean file (OpAQ has no field rows at all)",
        "  mixed  no rows in the clean file (OpAQ has no mixed rows at all)",
        "",
        "FULL GRID - AUC [95% CI] by score and study type",
        f"  {'score':<13} {'all':<22} {'online':<22} {'lab':<22} {'class':<22}",
    ]
    lookup = {(r["subset"], r["score"]): r for r in results}
    for sc in SCORES:
        cells_txt = []
        for sub in ("all", "online", "lab", "class"):
            r = lookup[(sub, sc)]
            cells_txt.append(f"{r['auc']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]")
        lines.append(f"  {sc:<13} " + " ".join(f"{t:<22}" for t in cells_txt))
    lines += [
        "",
        "Notes:",
        "- score and adjustment give the same pull once the gap is divided out",
        "  (pull = 1 - score = 1 - adjustment/(true - anchor)); their rows match",
        "  to 3 decimals.",
        "- The person's other-answer pull uses a 0..1 rank inside each question,",
        "  so extreme scores from tiny-gap questions cannot blow up the feature.",
        "- Model minus one item: a paired bootstrap (the same question resamples",
        "  for both). An interval that includes 0 means the model is not clearly",
        "  better than one earlier answer.",
        "- class has 2 studies and 6 questions (596 rows): the bootstrap resamples",
        "  questions, so the interval covers question variation only, not study",
        "  variation. Treat class as tentative; one other answer alone already",
        f"  gives AUC {lookup[('class', 'score')]['auc_one_item']:.3f} there.",
        "- Outside the small class subset, the only cell with a point AUC",
        "  at or above .60 is lab x absadjustment"
        f" ({lookup[('lab', 'absadjustment')]['auc']:.3f}); its interval starts at "
        f"{lookup[('lab', 'absadjustment')]['ci_low']:.3f}.",
        f"- All 4 class cells are at or above .60 (class, score column: "
        f"{lookup[('class', 'score')]['auc']:.3f}).",
        "- Questions with fewer than 10 people: 0.",
    ]
    text = "\n".join(lines) + "\n"
    summary = f"{OUT_DIR}/partb_summary.txt"
    with open(summary, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)

    try:
        all_rows = [r for r in results if r["subset"] == "all"]
        type_rows = [lookup[(t, "score")] for t in ("online", "lab", "class")]
        fig = make_figure(all_rows, type_rows, f"{OUT_DIR}/fig_partb")
        print("Figure:", fig or "not drawn (matplotlib is missing)")
    except Exception as e:  # keep the numbers even if the figure fails
        print("Figure not drawn:", e)
    print(f"wrote {out_csv} and {summary}")


if __name__ == "__main__":
    main()
