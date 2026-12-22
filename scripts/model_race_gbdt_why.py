#!/usr/bin/env python3
"""Where does the CatBoost gain come from? Feature-subset check.

Same 60,343 rows, features and 5 folds by question as model_race.py.
Uses the best tree model of model_race_gbdt.py (CatBoost, depth 4,
300 trees, lr .05, l2 3) and refits it with subsets of the 57 features.

Checks (AUC on the test folds):
  all features, question facts only (Xb), other answers only,
  all without anchor_pos, question-type dummies only,
  dummies + anchor_pos, dummies + gap_slog.

Run from the project root (needs catboost):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_gbdt_why.py

Writes out/model_race_gbdt_why.txt.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

try:
    from catboost import CatBoostClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"This script needs catboost ({exc})")

OUT = "out/model_race_gbdt_why.txt"
SEED_BASE = pb.SEED % (2 ** 31 - 1)


def main():
    cells, y, qid, folds = mr.make_folds()
    nb = folds[0]["nb"]
    d_all = folds[0]["sXtr"].shape[1]

    def run(cols):
        pred = np.zeros(len(y))
        for fd in folds:
            m = CatBoostClassifier(
                iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3.0,
                loss_function="Logloss", verbose=False, allow_writing_files=False,
                thread_count=4, random_seed=SEED_BASE + fd["f"])
            m.fit(fd["Xtr"][:, cols], fd["ytr"])
            pred[fd["te"]] = m.predict_proba(fd["Xte"][:, cols])[:, 1]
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
    lines = [
        "Where does the CatBoost gain come from? Feature-subset check",
        "Model: CatBoost, depth 4, 300 trees, lr .05, l2 3 (score column).",
        "Same 60,343 rows, features and 5 folds by question as model_race.py.",
        "",
        "CATBOOST WITH SUBSETS OF THE FEATURES (AUC on the test folds)",
    ]
    for name, cols in runs:
        a = run(cols)
        lines.append(f"  {name:<40} {a:.3f}")
        print(f"  CatBoost {name:<38} AUC {a:.3f}", flush=True)
    lines += [
        "",
        "Notes:",
        "- anchor_pos = where the anchor a person saw sits among the question's",
        "  anchors (0 = lowest, 1 = highest, 0.5 = only one anchor).",
        "- gap_slog = log of the relative gap (anchor - true) / |true|; it also",
        "  tells the low and high anchor groups apart inside a question.",
        "- question-type dummies = the 10 one-hot study-detail columns",
        "  (experiment_type, incentive, direction, comparative_question,",
        "  stimulitype, sampletype, scaletype, anchortype, tasktype, published).",
        "- Baseline: one earlier answer AUC .519; simple logistic model .537;",
        "  small neural net .619.",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
