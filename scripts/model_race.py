#!/usr/bin/env python3
"""Day 2 follow-up: 14 models on the same rows, features and folds.

Question: can any of 14 models beat the logistic model (AUC .537)?
No new data. Same 60,343 person-question rows, same features and the same
5 folds by question as Day 2, Part B (scripts/partb_model.py), score column.

14 models + 2 baselines:
  baselines: biggest group (always 0), one earlier answer
  models:
   1 logistic regression, ridge 1.0 (the current model)
   2 logistic regression, ridge 0.1
   3 logistic regression, ridge 10
   4 logistic regression, question facts only
   5 logistic regression, other answers only
   6 logistic regression with squared terms
   7 least-squares line (linear regression on the 0/1 label)
   8 linear discriminant analysis (LDA)
   9 Gaussian naive Bayes
  10 decision stump (one split)
  11 bagged stumps (40 stumps)
  12 boosted stumps (60 rounds)
  13 1-D k-nearest neighbours (k = 200, other-answer pull)
  14 small neural net (1 hidden layer, 8 units)

HONEST RULE (fixed before the runs):
  A new model can replace the current model only if
    (a) its AUC is higher than the current model's AUC, and
    (b) the paired 95% range (1,000 bootstrap resamples over questions)
        for AUC(new model) - AUC(one earlier answer) lies fully above 0.
  Report all 14 models, pass or fail.

Run from the project root:

    python3 scripts/model_race.py

Writes (out/):
    model_race.csv         one row per model and baseline
    model_race_summary.txt the numbers to quote
"""
import csv
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402  (the Day 2 Part B code)

SCORE = "score"
OUT_DIR = "out"
N_BOOT = 1000
CURRENT_NAME = "logistic ridge 1.0 (current)"
BASELINES = ("biggest group (always 0)", "one earlier answer")


# ---------------------------------------------------------------- features
def std_fit(Xtr, Xte):
    """Standardise test columns with the training mean and SD."""
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    keep = sd > 1e-12
    a = np.zeros_like(Xtr)
    b = np.zeros_like(Xte)
    a[:, keep] = (Xtr[:, keep] - mu[keep]) / sd[keep]
    b[:, keep] = (Xte[:, keep] - mu[keep]) / sd[keep]
    return a, b


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def make_folds():
    """Same rows, labels, features and folds as partb_model.run_subset."""
    rows = pb.load_rows("out/opaq_clean.csv")
    cells = pb.build_cells(rows)
    assert len(cells) == 60_343, len(cells)
    y, rank = pb.top_third(cells, SCORE)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng = random.Random(pb.SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % pb.N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    qid = np.array([q[0] + "\x1f" + q[1] for q in questions])
    Xb = pb.base_matrix(cells)
    nb = Xb.shape[1]
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)
    sq_idx = [nb - 3, nb - 2, nb - 1, nb, nb + 1]  # gap_slog, log_true, anchor_pos, om, oc

    folds = []
    for f in range(pb.N_FOLDS):
        te = fold_of == f
        tr = ~te
        om, oc, omiss, oi = pb.other_features(rank, by_person, questions, fold_of, f)
        X = np.column_stack([Xb, om, oc, omiss])
        Xtr, Xte = X[tr], X[te]
        fd = {
            "f": f, "te": te, "ytr": y[tr], "oi_te": oi[te],
            "om_tr": om[tr], "om_te": om[te],
            "Xtr": Xtr, "Xte": Xte, "nb": nb,
        }
        fd["sXtr"], fd["sXte"] = std_fit(Xtr, Xte)
        X2tr = np.column_stack([Xtr, Xtr[:, sq_idx] ** 2])
        X2te = np.column_stack([Xte, Xte[:, sq_idx] ** 2])
        fd["s2Xtr"], fd["s2Xte"] = std_fit(X2tr, X2te)
        folds.append(fd)
    return cells, y, qid, folds


# ------------------------------------------------------------------ models
def logistic_full(fd, lam):
    w = pb.fit_logistic(fd["sXtr"], fd["ytr"], lam=lam)
    return pb.predict(fd["sXte"], w)


def logistic_cols(which, lam=1.0):
    def fn(fd):
        cols = slice(0, fd["nb"]) if which == "base" else slice(fd["nb"], None)
        w = pb.fit_logistic(fd["sXtr"][:, cols], fd["ytr"], lam=lam)
        return pb.predict(fd["sXte"][:, cols], w)
    return fn


def logistic_squared(fd):
    w = pb.fit_logistic(fd["s2Xtr"], fd["ytr"], lam=1.0)
    return pb.predict(fd["s2Xte"], w)


def least_squares(fd):
    Xtr, Xte = fd["sXtr"], fd["sXte"]
    A = np.hstack([np.ones((len(Xtr), 1)), Xtr])
    coef, *_ = np.linalg.lstsq(A, fd["ytr"], rcond=None)
    return np.hstack([np.ones((len(Xte), 1)), Xte]) @ coef


def lda(fd):
    Xtr, Xte, ytr = fd["sXtr"], fd["sXte"], fd["ytr"]
    m1 = Xtr[ytr == 1].mean(axis=0)
    m0 = Xtr[ytr == 0].mean(axis=0)
    Z1 = Xtr[ytr == 1] - m1
    Z0 = Xtr[ytr == 0] - m0
    cov = (Z1.T @ Z1 + Z0.T @ Z0) / (len(Xtr) - 2)
    w = np.linalg.solve(cov + 1e-4 * np.eye(cov.shape[0]), m1 - m0)
    return Xte @ w


def gaussian_nb(fd):
    Xtr, Xte, ytr = fd["sXtr"], fd["sXte"], fd["ytr"]
    out = np.zeros(len(Xte))
    for cls, sign in ((0, -1.0), (1, 1.0)):
        Xc = Xtr[ytr == cls]
        mu = Xc.mean(axis=0)
        var = Xc.var(axis=0) + 1e-6
        ll = (-0.5 * np.sum(np.log(2.0 * np.pi * var))
              - 0.5 * np.sum((Xte - mu) ** 2 / var, axis=1)
              + math.log(len(Xc) / len(Xtr)))
        out += sign * ll
    return out


def fit_stump(Xtr, ytr, rng=None, n_features=None):
    """One split: pick the feature with the largest training AUC distance
    from .5, orient it, put the cut so the top share matches the label share."""
    n, d = Xtr.shape
    if n_features is None or n_features >= d:
        cand = range(d)
    else:
        cand = rng.choice(d, size=n_features, replace=False)
    best = None
    for j in cand:
        x = Xtr[:, j]
        if x.min() == x.max():
            continue
        a = pb.auc(ytr, x)
        if a is None:
            continue
        score = abs(a - 0.5)
        if best is None or score > best[0]:
            best = (score, int(j), 1.0 if a >= 0.5 else -1.0)
    if best is None:
        return None
    _, j, sign = best
    x = sign * Xtr[:, j]
    k = max(1, int(round(n * float(ytr.mean()))))
    thr = float(np.sort(x)[-k])
    return j, sign, thr


def decision_stump(fd):
    s = fit_stump(fd["sXtr"], fd["ytr"])
    if s is None:
        return np.zeros(len(fd["sXte"]))
    j, sign, thr = s
    return (sign * fd["sXte"][:, j] >= thr).astype(float)


def bagged_stumps(fd, n_trees=40, n_features=12):
    Xtr, Xte, ytr = fd["sXtr"], fd["sXte"], fd["ytr"]
    rng = np.random.default_rng(pb.SEED + 17 * fd["f"])
    n = len(Xtr)
    votes = np.zeros(len(Xte))
    for _ in range(n_trees):
        idx = rng.integers(0, n, n)
        s = fit_stump(Xtr[idx], ytr[idx], rng=rng, n_features=n_features)
        if s is None:
            continue
        j, sign, thr = s
        votes += (sign * Xte[:, j] >= thr)
    return votes / n_trees


def boosted_stumps(fd, n_rounds=60, lr=0.1):
    """Gradient boosting of one-split trees on the logistic loss."""
    Xtr, Xte, ytr = fd["sXtr"], fd["sXte"], fd["ytr"]
    n, d = Xtr.shape
    p0 = min(max(float(ytr.mean()), 1e-6), 1 - 1e-6)
    F_tr = np.full(n, math.log(p0 / (1.0 - p0)))
    F_te = np.zeros(len(Xte))
    orders = [np.argsort(Xtr[:, j], kind="mergesort") for j in range(d)]
    xsorted = [Xtr[orders[j], j] for j in range(d)]
    k = np.arange(1, n)
    for _ in range(n_rounds):
        r = ytr - sigmoid(F_tr)
        best = None
        for j in range(d):
            order = orders[j]
            xj = xsorted[j]
            csum = np.cumsum(r[order])
            total = csum[-1]
            valid = xj[1:] > xj[:-1]
            if not valid.any():
                continue
            gain = csum[:-1] ** 2 / k + (total - csum[:-1]) ** 2 / (n - k)
            gain = np.where(valid, gain, -np.inf)
            i = int(np.argmax(gain))
            if best is None or gain[i] > best[0]:
                best = (gain[i], j, i + 1)
        if best is None:
            break
        _, j, split = best
        order = orders[j]
        thr = 0.5 * (xsorted[j][split - 1] + xsorted[j][split])
        left = r[order[:split]].mean()
        right = r[order[split:]].mean()
        F_tr += lr * np.where(Xtr[:, j] >= thr, right, left)
        F_te += lr * np.where(Xte[:, j] >= thr, right, left)
    return F_te


def knn_1d(fd, k=200):
    """k nearest training rows by the other-answer pull rank (0..1)."""
    xtr, ytr, xte = fd["om_tr"], fd["ytr"], fd["om_te"]
    order = np.argsort(xtr, kind="mergesort")
    xs = xtr[order]
    csum = np.concatenate([[0.0], np.cumsum(ytr[order])])
    n = len(xs)
    pos = np.searchsorted(xs, xte)
    lo = np.clip(pos - k // 2, 0, n - k)
    return (csum[lo + k] - csum[lo]) / k


def neural_net(fd, hidden=8, iters=120, lr=0.01, l2=1e-3):
    """Small neural net: 1 hidden layer, tanh, Adam, logistic loss."""
    rng = np.random.default_rng(pb.SEED + 31 * fd["f"])
    Xtr, Xte, ytr = fd["sXtr"], fd["sXte"], fd["ytr"][:, None]
    n, d = Xtr.shape
    A_tr = np.hstack([np.ones((n, 1)), Xtr])
    A_te = np.hstack([np.ones((len(Xte), 1)), Xte])
    W1 = rng.normal(0.0, 1.0 / math.sqrt(d), (d + 1, hidden))
    W1[0] = 0.0
    W2 = rng.normal(0.0, 1.0 / math.sqrt(hidden), (hidden + 1, 1))
    W2[0] = 0.0
    ms = [np.zeros_like(W1), np.zeros_like(W2)]
    vs = [np.zeros_like(W1), np.zeros_like(W2)]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, iters + 1):
        H = np.tanh(A_tr @ W1)
        H1 = np.hstack([np.ones((n, 1)), H])
        p = sigmoid(H1 @ W2)
        dz = (p - ytr) / n
        gW2 = H1.T @ dz
        gW2[1:] += l2 * W2[1:]
        dH = (dz @ W2[1:].T) * (1.0 - H * H)
        gW1 = A_tr.T @ dH
        gW1[1:] += l2 * W1[1:]
        for i, (P, G) in enumerate(((W1, gW1), (W2, gW2))):
            ms[i] = b1 * ms[i] + (1.0 - b1) * G
            vs[i] = b2 * vs[i] + (1.0 - b2) * G * G
            P -= lr * (ms[i] / (1.0 - b1 ** t)) / (
                np.sqrt(vs[i] / (1.0 - b2 ** t)) + eps)
    H = np.tanh(A_te @ W1)
    return sigmoid(np.hstack([np.ones((len(Xte), 1)), H]) @ W2).ravel()


MODELS = [
    (CURRENT_NAME, lambda fd: logistic_full(fd, 1.0),
     "same model as Day 2, Part B"),
    ("logistic ridge 0.1", lambda fd: logistic_full(fd, 0.1),
     "less penalty on the weights"),
    ("logistic ridge 10", lambda fd: logistic_full(fd, 10.0),
     "more penalty on the weights"),
    ("logistic, question facts only", logistic_cols("base"),
     "no other-answer pull features"),
    ("logistic, other answers only", logistic_cols("other"),
     "no question facts"),
    ("logistic with squared terms", logistic_squared,
     "adds squares of 5 numeric/fraction features"),
    ("least-squares line", least_squares,
     "linear regression on the 0/1 label"),
    ("linear discriminant (LDA)", lda,
     "one shared covariance, linear score"),
    ("Gaussian naive Bayes", gaussian_nb,
     "features treated as independent"),
    ("decision stump", decision_stump,
     "one feature, one cut"),
    ("bagged stumps (40)", bagged_stumps,
     "40 stumps, 12 random features each, bootstrap rows"),
    ("boosted stumps (60 rounds)", boosted_stumps,
     "gradient boosting, one split per round, lr 0.1"),
    ("1-D k-nearest neighbours (k=200)", knn_1d,
     "neighbours by other-answer pull rank only"),
    ("small neural net (8 hidden units)", neural_net,
     "1 hidden layer, tanh, Adam, weight decay 1e-3"),
]


def main():
    cells, y, qid, folds = make_folds()

    # Pool the test-fold guesses of each model across the 5 folds.
    preds = {}
    for name, fn, _ in MODELS:
        pred = np.zeros(len(y))
        for fd in folds:
            pred[fd["te"]] = fn(fd)
        preds[name] = pred
        print(f"  fitted {name:<38} AUC {pb.auc(y, pred):.4f}")
    one_item = np.zeros(len(y))
    for fd in folds:
        one_item[fd["te"]] = fd["oi_te"]
    preds[BASELINES[0]] = np.zeros(len(y))       # all tied -> AUC .500
    preds[BASELINES[1]] = one_item

    # Check that this script rebuilds the Day 2 Part B result exactly.
    current_auc = pb.auc(y, preds[CURRENT_NAME])
    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="",
              encoding="utf-8") as f:
        partb_auc = next(float(r["auc"]) for r in csv.DictReader(f)
                         if r["subset"] == "all" and r["score"] == SCORE)
    assert abs(current_auc - partb_auc) < 5e-5, (current_auc, partb_auc)

    # Evaluate every model with the paired bootstrap over questions.
    rows = []
    for name, kind in ([(b, "baseline") for b in BASELINES]
                       + [(n, "model") for n, _, _ in MODELS]):
        note = next((t for n, _, t in MODELS if n == name), "simple baseline")
        pred = preds[name]
        a = pb.auc(y, pred)
        ci_low, ci_high, d_low, d_high = pb.bootstrap_ci(
            y, pred, one_item, qid, n_boot=N_BOOT, seed=pb.SEED)
        beats = a > current_auc + 1e-12
        above = d_low > 0.0
        passes = kind == "model" and beats and above
        rows.append({
            "model": name, "kind": kind, "auc": a, "ci_low": ci_low,
            "ci_high": ci_high, "auc_minus_one_item": a - pb.auc(y, one_item),
            "diff_low": d_low, "diff_high": d_high,
            "beats_current": "yes" if beats else "no",
            "diff_above_zero": "yes" if above else "no",
            "passes_rule": ("yes" if passes else "no") if kind == "model" else "",
            "notes": note,
        })
        print(f"  {name:<38} AUC {a:.3f} [{ci_low:.3f}, {ci_high:.3f}] "
              f"minus one {a - pb.auc(y, one_item):+.3f} [{d_low:+.3f}, {d_high:+.3f}]"
              + ("  PASSES" if passes else ""))

    # ---- out/model_race.csv -------------------------------------------
    cols = ["model", "kind", "auc", "ci_low", "ci_high", "auc_minus_one_item",
            "diff_low", "diff_high", "beats_current", "diff_above_zero",
            "passes_rule", "notes"]
    csv_path = os.path.join(OUT_DIR, "model_race.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([
                r["model"], r["kind"], f"{r['auc']:.4f}", f"{r['ci_low']:.4f}",
                f"{r['ci_high']:.4f}", f"{r['auc_minus_one_item']:+.4f}",
                f"{r['diff_low']:+.4f}", f"{r['diff_high']:+.4f}",
                r["beats_current"], r["diff_above_zero"], r["passes_rule"],
                r["notes"],
            ])

    # ---- out/model_race_summary.txt ------------------------------------
    cur = next(r for r in rows if r["model"] == CURRENT_NAME)
    one_auc = pb.auc(y, one_item)
    passers = [r for r in rows if r["passes_rule"] == "yes"]
    model_rows = [r for r in rows if r["kind"] == "model"]
    best = max(model_rows, key=lambda r: r["auc"])
    lines = [
        "Day 2 follow-up - can another model beat the logistic model?",
        f"Score column: {SCORE}; 60,343 person-question rows, 8,522 people, "
        "35 studies, 351 questions",
        "Same features and same 5 folds by question as Day 2, Part B.",
        f"Current model: logistic regression, ridge 1.0: AUC {cur['auc']:.3f} "
        f"[{cur['ci_low']:.3f}, {cur['ci_high']:.3f}]",
        f"One earlier answer baseline: AUC {one_auc:.3f}",
        "",
        "HONEST RULE (fixed before the runs):",
        "  A new model can replace the current model only if",
        "    (a) its AUC is higher than the current model's AUC, and",
        "    (b) the paired 95% range for AUC(new model) - AUC(one earlier",
        "        answer) lies fully above 0.",
        "",
        f"{'model':<38} {'AUC':>5}  {'95% range':<15} {'minus one':>9}  "
        f"{'95% range':<17} rule",
    ]
    for r in rows:
        tag = "baseline" if r["kind"] == "baseline" else (
            "PASSES" if r["passes_rule"] == "yes" else "no")
        lines.append(
            f"{r['model']:<38} {r['auc']:>5.3f}  "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_minus_one_item']:>+9.3f}  "
            f"[{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]  {tag}")
    lines += [
        "",
        f"Models that pass the rule: "
        + (", ".join(r["model"] for r in passers) if passers else "none"),
        f"Highest AUC of the 14 models: {best['model']} "
        f"({best['auc']:.3f}; minus one earlier answer "
        f"{best['auc_minus_one_item']:+.3f} "
        f"[{best['diff_low']:+.3f}, {best['diff_high']:+.3f}])",
    ]
    if passers:
        pick = max(passers, key=lambda r: r["auc"])
        lines.append(f"Decision: use {pick['model']} (AUC {pick['auc']:.3f}). "
                     "Score and study-type checks: see "
                     "out/model_race_by_subset_summary.txt.")
    else:
        lines.append("Decision: no model passes. Keep the simple logistic "
                     "model (ridge 1.0), AUC .537.")
    lines += [
        "",
        "Notes:",
        "- 'beats current' compares each model with the current model's AUC.",
        "  The current model is one of the 14, so it does not beat itself.",
        "- The paired range uses 1,000 bootstrap resamples over questions",
        "  (the same resample for the model and the one-item baseline).",
        "- 14 models were tried. The best of 14 can look a little better by",
        "  chance. That is why the rule was fixed before the runs.",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}")


if __name__ == "__main__":
    main()
