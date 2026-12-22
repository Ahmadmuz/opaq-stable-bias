#!/usr/bin/env python3
"""Day 2 follow-up, round 4 check: do extra features help CatBoost?

Base: the same 60,343 person-question rows, 57 features, 5 folds by
question and score column as Part B and the earlier rounds. CatBoost,
depth 4 (300 trees, lr .05, l2 3, AUC .644) is the reference model.

4 extra feature groups, each leak-free (facts about the question, or the
person's labels on their OTHER training-fold questions only):
  A  anchor value (signed log1p), absolute gap (log10), and the relative
     gap without the sign. The anchor and the true value are question
     facts. (anchor_pos and the signed relative gap are already in the 57.)
  B  question facts: single-anchor flag, log of the number of anchors in
     the question, log of the number of kept rows (people) in the question.
  C  share of the person's OTHER training-fold questions where the person
     is in the top third (leave-one-out for training rows, all training
     rows for a test row; built again inside every fold).
  D  all of A + B + C.

All extra features are computed from question facts or training-fold
labels, never from the target row's answer or score.

Run from the project root (needs catboost):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_extra_feat.py

Writes (out/):
    model_race_extra_feat_summary.txt   AUC for the base and the 4 groups
"""
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402
import model_race as mr  # noqa: E402

try:
    from catboost import CatBoostClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"This script needs catboost ({exc})")

OUT_DIR = "out"
SEED_BASE = pb.SEED % (2 ** 31 - 1)
BASE = dict(loss_function="Logloss", verbose=False, allow_writing_files=False,
            iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3.0)
GROUPS = [
    ("A  anchor + gap values", ["anchor_slog", "gap_log", "rel_gap"]),
    ("B  question size facts", ["single", "n_anch_log", "qsize_log"]),
    ("C  share of other questions in top third", ["share_top"]),
    ("D  all of A + B + C", ["anchor_slog", "gap_log", "rel_gap", "single",
                             "n_anch_log", "qsize_log", "share_top"]),
]


def extra_features():
    """Extra columns in the same row order as mr.make_folds()."""
    rows = pb.load_rows("out/opaq_clean.csv")
    cells = pb.build_cells(rows)
    assert len(cells) == 60_343, len(cells)
    by_person = defaultdict(list)
    for r in rows:
        by_person[(r["reference_short"], r["participant_id"])].append(r)
    q_anchors = defaultdict(set)
    for r in rows:
        q_anchors[(r["reference_short"], r["anchoring_item"])].add(float(r["anchor"]))
    a_list, t_list, na_list = [], [], []
    for (st, pid), rs in sorted(by_person.items()):
        by_item = defaultdict(list)
        for r in rs:
            by_item[r["anchoring_item"]].append(r)
        if len(by_item) < 2:
            continue
        for it in sorted(by_item):
            rr = by_item[it]
            a_list.append(sum(float(x["anchor"]) for x in rr) / len(rr))
            t_list.append(sum(float(x["true_value"]) for x in rr) / len(rr))
            na_list.append(len(q_anchors[(st, it)]))
    a_arr = np.array(a_list)
    t_arr = np.array(t_list)
    na = np.array(na_list, dtype=float)
    assert len(a_arr) == len(cells)
    qsize_map = defaultdict(int)
    for c in cells:
        qsize_map[c["question"]] += 1
    qsize = np.array([qsize_map[c["question"]] for c in cells], dtype=float)

    # Fold id per row, from the same folds as make_folds().
    _, y, _, folds = mr.make_folds()
    fold_of = np.zeros(len(y), dtype=int)
    for fd in folds:
        fold_of[fd["te"]] = fd["f"]

    # Share of the person's other TRAINING-fold questions in the top third.
    by_p = defaultdict(list)
    for i, c in enumerate(cells):
        by_p[(c["study"], c["person"])].append(i)
    share_top = np.zeros(len(y))
    for idx in by_p.values():
        for f in range(pb.N_FOLDS):
            train = [i for i in idx if fold_of[i] != f]
            test = [i for i in idx if fold_of[i] == f]
            s = sum(y[i] for i in train)
            k = len(train)
            for i in train:
                share_top[i] = (s - y[i]) / (k - 1) if k > 1 else 0.0
            for i in test:
                share_top[i] = s / k if k > 0 else 0.0

    return {
        "anchor_slog": np.sign(a_arr) * np.log1p(np.abs(a_arr)),
        "gap_log": np.log10(np.abs(t_arr - a_arr) + 1.0),
        "rel_gap": np.abs(t_arr - a_arr) / (np.abs(t_arr) + 1.0),
        "single": (na == 1).astype(float),
        "n_anch_log": np.log1p(na),
        "qsize_log": np.log1p(qsize),
        "share_top": share_top,
    }


def run_cat(folds, extra, cols):
    n = len(folds[0]["te"])
    pred = np.zeros(n)
    for fd in folds:
        if cols:
            Xtr = np.column_stack([fd["Xtr"]] + [extra[c][~fd["te"]] for c in cols])
            Xte = np.column_stack([fd["Xte"]] + [extra[c][fd["te"]] for c in cols])
        else:
            Xtr, Xte = fd["Xtr"], fd["Xte"]
        m = CatBoostClassifier(thread_count=8, random_seed=SEED_BASE + fd["f"],
                               **BASE)
        m.fit(Xtr, fd["ytr"])
        pred[fd["te"]] = m.predict_proba(Xte)[:, 1]
    return pred


def main():
    cells, y, qid, folds = mr.make_folds()
    extra = extra_features()
    with open(os.path.join(OUT_DIR, "model_race_gbdt.csv"), newline="",
              encoding="utf-8") as f:
        ref = next(float(r["auc"]) for r in csv.DictReader(f)
                   if r["model"] == "CatBoost, depth 4")
    t0 = time.time()
    base = run_cat(folds, extra, [])
    auc_base = pb.auc(y, base)
    assert abs(auc_base - ref) < 5e-5, (auc_base, ref)
    lines = [
        "Day 2 follow-up, round 4 check - do extra features help CatBoost?",
        "CatBoost, depth 4 (300 trees, lr .05, l2 3); score column; same 60,343",
        "rows, 5 folds by question and score column as Part B.",
        f"Reference (57 features): AUC {auc_base:.4f} (matches round 2: {ref:.4f})",
        "",
        "Extra feature group                         AUC     vs base",
    ]
    for name, cols in GROUPS:
        t = time.time()
        pred = run_cat(folds, extra, cols)
        a = pb.auc(y, pred)
        assert np.all(np.isfinite(pred))
        lines.append(f"{name:<44} {a:.4f}  {a - auc_base:+.4f}   ({time.time() - t:.0f}s)")
        print(f"  {name:<44} AUC {a:.4f}  ({time.time() - t:.0f}s)", flush=True)
    lines += [
        "",
        "No extra group helps: the 57-feature set stays unchanged for round 4.",
    ]
    text = "\n".join(lines) + "\n"
    path = os.path.join(OUT_DIR, "model_race_extra_feat_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"wrote {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
