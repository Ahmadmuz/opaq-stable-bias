#!/usr/bin/env python3
"""Why did the small neural net reach AUC .619? Extra checks (score column).

Uses the same 60,343 rows, features and 5 folds by question as
model_race.py. No new data.

Checks:
 1. Neural net with subsets of the features (AUC on the test folds):
      all features                         (same as model_race.py)
      question facts only (Xb)             (dummies + gap_slog, log_true, anchor_pos)
      other answers only (om, oc, omiss)
      without anchor_pos (all but that column)
      question-type dummies only
      dummies + anchor_pos
      dummies + gap_slog
 2. Logistic regression (ridge 10) with anchor_pos x question-type terms.
 3. Anchor split in the score column: questions that used both a low and a
    high anchor (at least 10 people each): share in the top third for the
    low-anchor group and the high-anchor group, the within-question AUC of
    anchor position, how often each group has the higher share, and the
    same split by task type.

Writes out/model_race_drivers.txt.
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

OUT = "out/model_race_drivers.txt"


def main():
    cells, y, qid, folds = mr.make_folds()
    nb = folds[0]["nb"]
    d_all = folds[0]["sXtr"].shape[1]

    def run_nn(cols):
        pred = np.zeros(len(y))
        for fd in folds:
            fd2 = dict(fd)
            fd2["sXtr"] = fd["sXtr"][:, cols]
            fd2["sXte"] = fd["sXte"][:, cols]
            pred[fd["te"]] = mr.neural_net(fd2)
        return pb.auc(y, pred)

    all_cols = list(range(d_all))
    runs = [
        ("all features", all_cols),
        ("question facts only (Xb)", list(range(nb))),
        ("other answers only (om, oc, omiss)", list(range(nb, d_all))),
        ("all without anchor_pos", [j for j in all_cols if j != nb - 1]),
        ("question-type dummies only", list(range(nb - 3))),
        ("dummies + anchor_pos", list(range(nb - 3)) + [nb - 1]),
        ("dummies + gap_slog", list(range(nb - 3)) + [nb - 3]),
    ]
    nn_aucs = []
    for name, cols in runs:
        a = run_nn(cols)
        nn_aucs.append((name, a))
        print(f"  NN {name:<38} AUC {a:.3f}")

    def with_inter(fd):
        Xtr, Xte = fd["Xtr"], fd["Xte"]
        ap_tr, ap_te = Xtr[:, nb - 1:nb], Xte[:, nb - 1:nb]
        dum_tr, dum_te = Xtr[:, :nb - 3], Xte[:, :nb - 3]
        A = np.hstack([Xtr, ap_tr * dum_tr,
                       ap_tr * Xtr[:, nb - 3:nb - 2], ap_tr * Xtr[:, nb - 2:nb - 1]])
        B = np.hstack([Xte, ap_te * dum_te,
                       ap_te * Xte[:, nb - 3:nb - 2], ap_te * Xte[:, nb - 2:nb - 1]])
        return mr.std_fit(A, B)

    pred = np.zeros(len(y))
    for fd in folds:
        a, b = with_inter(fd)
        w = pb.fit_logistic(a, fd["ytr"], lam=10.0)
        pred[fd["te"]] = pb.predict(b, w)
    inter_auc = pb.auc(y, pred)
    print(f"  logistic + anchor_pos x dummies       AUC {inter_auc:.3f}")

    # Anchor split (score column): low vs high anchor inside the same question.
    Xb = pb.base_matrix(cells)
    pos = Xb[:, -1]
    qs = np.array(qid)
    qtype = {q: c["raw"]["tasktype"] for c, q in zip(cells, qid)}
    byq = defaultdict(list)
    for i, q in enumerate(qs):
        byq[q].append(i)
    splits = []
    for q, idx in byq.items():
        idx = np.array(idx)
        p, yy = pos[idx], y[idx]
        lo, hi = p < 0.25, p > 0.75
        if lo.sum() >= 10 and hi.sum() >= 10:
            splits.append((q, float(yy[lo].mean()), float(yy[hi].mean()),
                           int(lo.sum()), int(hi.sum())))
    n_q = len(splits)
    low_rate = float(np.mean([s[1] for s in splits]))
    high_rate = float(np.mean([s[2] for s in splits]))
    low_higher = sum(1 for s in splits if s[1] > s[2])
    high_higher = sum(1 for s in splits if s[1] < s[2])
    num = sum(n1 * r1 * n0 * (1 - r0) for _, r0, r1, n0, n1 in splits)
    den = sum((n1 * r1 + n0 * r0) * (n1 * (1 - r1) + n0 * (1 - r0))
              for _, r0, r1, n0, n1 in splits)
    within_auc = num / den
    by_type = defaultdict(list)
    for s in splits:
        by_type[qtype[s[0]]].append(s)
    type_lines = []
    for t, v in sorted(by_type.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(v) < 3:
            continue
        lo_m = float(np.mean([s[1] for s in v]))
        hi_m = float(np.mean([s[2] for s in v]))
        n_low = sum(1 for s in v if s[1] > s[2])
        type_lines.append(
            f"  {t:<18} {len(v):>3} questions   low-anchor {lo_m:.3f}   "
            f"high-anchor {hi_m:.3f}   low > high in {n_low} of {len(v)}")

    lines = [
        "Why did the small neural net reach AUC .619? Extra checks (score column)",
        "Same 60,343 rows, features and 5 folds by question as model_race.py.",
        "",
        "1. NEURAL NET WITH SUBSETS OF THE FEATURES (AUC on the test folds)",
    ]
    for name, a in nn_aucs:
        lines.append(f"  {name:<40} {a:.3f}")
    lines += [
        "",
        "2. LOGISTIC REGRESSION WITH ANCHOR POSITION x QUESTION-TYPE TERMS",
        f"  simple logistic model (ridge 1.0)        {0.5368:.3f}",
        f"  logistic + anchor_pos x dummies (ridge 10) {inter_auc:.3f}",
        "",
        "3. ANCHOR SPLIT (score column)",
        f"  Questions that used both a low and a high anchor (>= 10 people each): {n_q}",
        f"  Share in the top third, low-anchor group : {low_rate:.3f}  (mean over the {n_q} questions)",
        f"  Share in the top third, high-anchor group: {high_rate:.3f}",
        f"  Within-question AUC of high vs low anchor: {within_auc:.3f}",
        "  (below 0.50: the low-anchor group is more often in the top third)",
        f"  Questions where the low-anchor group has the higher share : {low_higher} of {n_q}",
        f"  Questions where the high-anchor group has the higher share: {high_higher} of {n_q}",
        "  By task type (task types with 3 or more such questions):",
    ] + type_lines + [
        "",
        "Notes:",
        "- anchor_pos = where the anchor a person saw sits among the question's",
        "  anchors (0 = lowest, 1 = highest, 0.5 = only one anchor).",
        "- gap_slog = log of the relative gap (anchor - true) / |true|; it also",
        "  tells the low and high anchor groups apart inside a question.",
        "- The net's gain over the simple model comes mostly from question facts",
        "  (which anchor a person saw and the question type), not from the",
        "  person's other answers.",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
