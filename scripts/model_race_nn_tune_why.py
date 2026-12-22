#!/usr/bin/env python3
"""Where does the best tuned neural net's gain come from? Feature-subset check.

Same 60,343 rows, features and 5 folds by question as model_race.py.
Model: neural net, 128 hidden units, 600 steps, lr .01, weight decay 1e-3
(best setting of round 3, AUC .647). Refits the net with subsets of the
57 features (AUC on the test folds):
  all features (must reproduce .647 from model_race_nn_tune.csv)
  question facts only (Xb)
  other answers only (om, oc, omiss)
  all without anchor_pos

Run from the project root:

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_nn_tune_why.py

Writes out/model_race_nn_tune_why.txt.
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

H = 128
T = 600
OUT = "out/model_race_nn_tune_why.txt"


def main():
    cells, y, qid, folds = mr.make_folds()
    nb = folds[0]["nb"]
    d_all = folds[0]["sXtr"].shape[1]

    with open("out/model_race_nn_tune.csv", newline="", encoding="utf-8") as f:
        ref = next(float(r["auc"]) for r in csv.DictReader(f)
                   if r["hidden"] == str(H) and r["iters"] == str(T))

    def run(cols):
        pred = np.zeros(len(y))
        for fd in folds:
            fd2 = dict(fd)
            fd2["sXtr"] = fd["sXtr"][:, cols]
            fd2["sXte"] = fd["sXte"][:, cols]
            pred[fd["te"]] = mr.neural_net(fd2, hidden=H, iters=T)
        return pb.auc(y, pred)

    all_cols = list(range(d_all))
    runs = [
        ("all features", all_cols),
        ("question facts only (Xb)", list(range(nb))),
        ("other answers only (om, oc, omiss)", list(range(nb, d_all))),
        ("all without anchor_pos", [j for j in all_cols if j != nb - 1]),
    ]
    lines = [
        "Where does the best tuned neural net's gain come from? Feature-subset check",
        f"Model: neural net, {H} hidden units, {T} steps, lr .01, l2 1e-3 (score column).",
        "Same 60,343 rows, features and 5 folds by question as model_race.py.",
        "",
        "NEURAL NET (128 units, 600 steps) WITH SUBSETS OF THE FEATURES (AUC on the test folds)",
    ]
    for name, cols in runs:
        t0 = time.time()
        a = run(cols)
        if name == "all features":
            assert abs(a - ref) < 5e-5, (a, ref)
        lines.append(f"  {name:<40} {a:.3f}   ({time.time() - t0:.0f}s)")
        print(f"  net {name:<38} AUC {a:.3f} ({time.time() - t0:.0f}s)", flush=True)
    lines += [
        "",
        "For comparison (from model_race_gbdt_why.txt and model_race_drivers.txt):",
        "  CatBoost, depth 4: all .644; question facts only .623; other answers only .525.",
        "  Neural net 8 units, 120 steps: question facts only .589; other answers only .532.",
        "  Baseline: one earlier answer .519; simple logistic model .537; CatBoost .644.",
        "",
        "Notes:",
        "- anchor_pos = where the anchor a person saw sits among the question's",
        "  anchors (0 = lowest, 1 = highest, 0.5 = only one anchor).",
        "- question-type dummies = the 10 one-hot study-detail columns",
        "  (experiment_type, incentive, direction, comparative_question,",
        "  stimulitype, sampletype, scaletype, anchortype, tasktype, published).",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
