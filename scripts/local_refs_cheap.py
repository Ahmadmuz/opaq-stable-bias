#!/usr/bin/env python3
"""Quick reference out-of-fold predictions (simple, one-item, CatBoost depth 4).

Cheap part of the reference predictions used by local_kumo_run.py --mode
combine: the simple logistic model and one-item baseline on the same 57
features and folds, plus CatBoost depth 4. Writes out/local_refs_oof.csv;
scripts/local_refs_oof.py later replaces it with the full set (adds the
tuned net, hist GBDT, 5-seed CatBoost depth 5, C3 and S1) if it is run.
Run: PYTHONPATH=/tmp/pylib_boost python3 scripts/local_refs_cheap.py
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402
import model_race as mr  # noqa: E402

OUT = "out/local_refs_oof.csv"
TXT = "out/local_refs_cheap_summary.txt"
SEED_BASE = pb.SEED % (2 ** 31 - 1)


def main():
    t0 = time.time()
    cells, y, qid, folds = mr.make_folds()
    n = len(y)
    fold_of = np.zeros(n, dtype=int)
    simple = np.zeros(n)
    one_item = np.zeros(n)
    cat4 = np.zeros(n)
    try:
        from catboost import CatBoostClassifier
    except ImportError:
        CatBoostClassifier = None
    for fd in folds:
        te = fd["te"]
        fold_of[te] = fd["f"]
        one_item[te] = fd["oi_te"]
        simple[te] = mr.logistic_full(fd, 1.0)
        if CatBoostClassifier is not None:
            m = CatBoostClassifier(loss_function="Logloss", verbose=False,
                                   allow_writing_files=False, thread_count=4,
                                   random_seed=SEED_BASE + fd["f"], iterations=300,
                                   depth=4, learning_rate=0.05, l2_leaf_reg=3.0)
            m.fit(fd["Xtr"], fd["ytr"])
            cat4[te] = m.predict_proba(fd["Xte"])[:, 1]
    a_simple = pb.auc(y, simple)
    a_one = pb.auc(y, one_item)
    lines = [
        "Quick reference out-of-fold predictions (local)",
        f"simple logistic (ridge 1.0): {a_simple:.6f}  folds "
        + " ".join(f"{pb.auc(y[fold_of == k], simple[fold_of == k]):.4f}" for k in range(5)),
        f"one earlier answer:           {a_one:.6f}",
    ]
    cols = [("one_item", one_item), ("simple", simple)]
    if CatBoostClassifier is not None:
        lines.append(f"CatBoost, depth 4:            {pb.auc(y, cat4):.6f}  folds "
                     + " ".join(f"{pb.auc(y[fold_of == k], cat4[fold_of == k]):.4f}"
                                for k in range(5)))
        cols.append(("cat4", cat4))
    else:
        lines.append("CatBoost not available: cat4 column left out")
    lines += [
        f"checks: simple vs saved .536756, one_item vs saved .518770, cat4 vs saved .643764",
    ]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "fold", "question", "y"] + [c[0] for c in cols])
        for i in range(n):
            w.writerow([i, int(fold_of[i]), "\x1f".join(
                [c for c in (qid[i].split("\x1f"),)][0]), int(y[i])]
                + [f"{p[i]:.8f}" for _, p in cols])
    text = "\n".join(lines) + "\n"
    with open(TXT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"wrote {OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
