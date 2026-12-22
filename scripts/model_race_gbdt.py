#!/usr/bin/env python3
"""Day 2 follow-up, round 2: gradient boosted trees on the same rows,
features and folds, with the same honest rule.

No new data. Same 60,343 person-question rows, same 57 features, same 5
folds by question and same score column as Part B and model_race.py.

9 gradient boosted tree models, fixed before the runs (no tuning on the
test folds, all reported):
  scikit-learn HistGradientBoostingClassifier (fast histogram GBDT):
   1 hist GBDT, 7 leaves      300 trees, lr .05, leaf 7, min leaf 200, l2 1
   2 hist GBDT, 15 leaves     200 trees, lr .05, leaf 15, min leaf 100, l2 1
   3 hist GBDT, 31 leaves     200 trees, lr .05, leaf 31, min leaf 50, l2 1
   4 hist GBDT, 15 leaves, slow  600 trees, lr .02, leaf 15, min leaf 100, l2 5
  CatBoost (ordered boosting, symmetric trees):
   5 CatBoost, depth 3        300 trees, lr .05, l2 3
   6 CatBoost, depth 4        300 trees, lr .05, l2 3
   7 CatBoost, depth 6        300 trees, lr .05, l2 3
   8 CatBoost, depth 4, slow  800 trees, lr .02, l2 3
  scikit-learn GradientBoostingClassifier (classic, one tree at a time):
   9 classic GBDT, depth 3    150 trees, lr .05, subsample .8

LightGBM and XGBoost need the libomp library, which is not installed on
this Mac, so they are not run.

HONEST RULE (same as model_race.py, fixed before the runs):
  A new model can replace the simple logistic model (AUC .537) only if
    (a) its AUC is higher than the simple model's AUC, and
    (b) the paired 95% range (1,000 bootstrap resamples over questions)
        for AUC(new model) - AUC(one earlier answer) lies fully above 0.
  A new model can replace the small neural net (AUC .619) only if
    (a) its AUC is higher than the neural net's AUC, and
    (b) the paired 95% range for AUC(new model) - AUC(neural net) lies
        fully above 0.

Run from the project root (needs scikit-learn and catboost):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_gbdt.py

Writes (out/):
    model_race_gbdt.csv         one row per model, plus the 3 references
    model_race_gbdt_summary.txt the numbers to quote
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

try:
    from sklearn.ensemble import (GradientBoostingClassifier,  # noqa: E402
                                  HistGradientBoostingClassifier)
    from catboost import CatBoostClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "This script needs scikit-learn and catboost. Example: "
        "python3 -m pip install --target /tmp/pylib_boost scikit-learn catboost"
        f"\n({exc})")

SCORE = "score"
OUT_DIR = "out"
N_BOOT = 1000
CURRENT_NAME = "logistic ridge 1.0 (current)"
NN_NAME = "small neural net (8 hidden units)"
ONE_NAME = "one earlier answer"
SEED_BASE = pb.SEED % (2 ** 31 - 1)


# ------------------------------------------------------------------ models
def hgb(**kw):
    def fn(fd):
        m = HistGradientBoostingClassifier(
            early_stopping=False, random_state=SEED_BASE + fd["f"], **kw)
        m.fit(fd["Xtr"], fd["ytr"])
        return m.predict_proba(fd["Xte"])[:, 1]
    return fn


def cat(**kw):
    def fn(fd):
        m = CatBoostClassifier(
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=4, random_seed=SEED_BASE + fd["f"], **kw)
        m.fit(fd["Xtr"], fd["ytr"])
        return m.predict_proba(fd["Xte"])[:, 1]
    return fn


def gbc(**kw):
    def fn(fd):
        m = GradientBoostingClassifier(random_state=SEED_BASE + fd["f"], **kw)
        m.fit(fd["Xtr"], fd["ytr"])
        return m.predict_proba(fd["Xte"])[:, 1]
    return fn


GBDT_MODELS = [
    ("hist GBDT, 7 leaves", hgb(max_iter=300, learning_rate=0.05,
                                max_leaf_nodes=7, min_samples_leaf=200,
                                l2_regularization=1.0),
     "HistGradientBoostingClassifier: 300 trees, lr .05, leaf 7, min leaf 200, l2 1"),
    ("hist GBDT, 15 leaves", hgb(max_iter=200, learning_rate=0.05,
                                 max_leaf_nodes=15, min_samples_leaf=100,
                                 l2_regularization=1.0),
     "HistGradientBoostingClassifier: 200 trees, lr .05, leaf 15, min leaf 100, l2 1"),
    ("hist GBDT, 31 leaves", hgb(max_iter=200, learning_rate=0.05,
                                 max_leaf_nodes=31, min_samples_leaf=50,
                                 l2_regularization=1.0),
     "HistGradientBoostingClassifier: 200 trees, lr .05, leaf 31, min leaf 50, l2 1"),
    ("hist GBDT, 15 leaves, slow", hgb(max_iter=600, learning_rate=0.02,
                                       max_leaf_nodes=15, min_samples_leaf=100,
                                       l2_regularization=5.0),
     "HistGradientBoostingClassifier: 600 trees, lr .02, leaf 15, min leaf 100, l2 5"),
    ("CatBoost, depth 3", cat(iterations=300, depth=3, learning_rate=0.05,
                              l2_leaf_reg=3.0),
     "CatBoost: 300 trees, depth 3, lr .05, l2 3"),
    ("CatBoost, depth 4", cat(iterations=300, depth=4, learning_rate=0.05,
                              l2_leaf_reg=3.0),
     "CatBoost: 300 trees, depth 4, lr .05, l2 3"),
    ("CatBoost, depth 6", cat(iterations=300, depth=6, learning_rate=0.05,
                              l2_leaf_reg=3.0),
     "CatBoost: 300 trees, depth 6, lr .05, l2 3"),
    ("CatBoost, depth 4, slow", cat(iterations=800, depth=4, learning_rate=0.02,
                                    l2_leaf_reg=3.0),
     "CatBoost: 800 trees, depth 4, lr .02, l2 3"),
    ("classic GBDT, depth 3", gbc(n_estimators=150, max_depth=3,
                                  learning_rate=0.05, subsample=0.8),
     "GradientBoostingClassifier: 150 trees, depth 3, lr .05, subsample .8"),
]


def read_race_refs():
    """AUCs to reproduce from the earlier runs (checks the same folds)."""
    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="",
              encoding="utf-8") as f:
        cur = next(float(r["auc"]) for r in csv.DictReader(f)
                   if r["subset"] == "all" and r["score"] == SCORE)
    with open(os.path.join(OUT_DIR, "model_race.csv"), newline="",
              encoding="utf-8") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}
    nn = float(rows["small neural net (8 hidden units)"]["auc"])
    one = float(rows["one earlier answer"]["auc"])
    return cur, nn, one


def main():
    cells, y, qid, folds = mr.make_folds()
    cur_ref, nn_ref, one_ref = read_race_refs()

    preds = {}
    for name, fn, _ in GBDT_MODELS:
        pred = np.zeros(len(y))
        for fd in folds:
            pred[fd["te"]] = fn(fd)
        assert np.all(np.isfinite(pred)), name
        preds[name] = pred
        print(f"  fitted {name:<28} AUC {pb.auc(y, pred):.4f}", flush=True)

    # Reference models on exactly the same folds.
    cur = np.zeros(len(y))
    nn = np.zeros(len(y))
    one_item = np.zeros(len(y))
    for fd in folds:
        cur[fd["te"]] = mr.logistic_full(fd, 1.0)
        nn[fd["te"]] = mr.neural_net(fd)
        one_item[fd["te"]] = fd["oi_te"]
    cur_auc = pb.auc(y, cur)
    nn_auc = pb.auc(y, nn)
    one_auc = pb.auc(y, one_item)
    assert abs(cur_auc - cur_ref) < 5e-5, (cur_auc, cur_ref)
    assert abs(nn_auc - nn_ref) < 5e-5, (nn_auc, nn_ref)
    assert abs(one_auc - one_ref) < 5e-5, (one_auc, one_ref)
    print(f"  references: current {cur_auc:.4f}, one-item {one_auc:.4f}, "
          f"neural net {nn_auc:.4f}")

    rows = []

    def add(name, kind, pred, note):
        a = pb.auc(y, pred)
        ci_low, ci_high, d_low, d_high = pb.bootstrap_ci(
            y, pred, one_item, qid, n_boot=N_BOOT, seed=pb.SEED)
        _, _, n_low, n_high = pb.bootstrap_ci(
            y, pred, nn, qid, n_boot=N_BOOT, seed=pb.SEED)
        beats_cur = a > cur_auc + 1e-12
        above_one = d_low > 0.0
        passes = kind == "model" and beats_cur and above_one
        beats_nn = a > nn_auc + 1e-12
        above_nn = n_low > 0.0
        passes_nn = kind == "model" and beats_nn and above_nn
        rows.append({
            "model": name, "kind": kind, "auc": a, "ci_low": ci_low,
            "ci_high": ci_high, "auc_minus_one_item": a - one_auc,
            "diff_low": d_low, "diff_high": d_high,
            "beats_current": "yes" if beats_cur else "no",
            "diff_above_zero": "yes" if above_one else "no",
            "passes_rule": ("yes" if passes else "no") if kind == "model" else "",
            "nn_auc": nn_auc, "auc_minus_nn": a - nn_auc,
            "vs_nn_low": n_low, "vs_nn_high": n_high,
            "beats_nn": "yes" if beats_nn else "no",
            "passes_rule_vs_nn": ("yes" if passes_nn else "no") if kind == "model" else "",
            "notes": note,
        })
        print(f"  {name:<28} AUC {a:.3f} [{ci_low:.3f}, {ci_high:.3f}] "
              f"minus one {a - one_auc:+.3f} [{d_low:+.3f}, {d_high:+.3f}]"
              f"  vs net {a - nn_auc:+.3f} [{n_low:+.3f}, {n_high:+.3f}]"
              + ("  PASSES" if passes else ""), flush=True)

    add(ONE_NAME, "baseline", one_item, "simple baseline")
    add(CURRENT_NAME, "reference", cur, "same model as Day 2, Part B")
    add(NN_NAME, "reference", nn, "best model of the 14-model check")
    for name, _, note in GBDT_MODELS:
        add(name, "model", preds[name], note)

    # ---- out/model_race_gbdt.csv ---------------------------------------
    cols = ["model", "kind", "auc", "ci_low", "ci_high", "auc_minus_one_item",
            "diff_low", "diff_high", "beats_current", "diff_above_zero",
            "passes_rule", "nn_auc", "auc_minus_nn", "vs_nn_low", "vs_nn_high",
            "beats_nn", "passes_rule_vs_nn", "notes"]
    csv_path = os.path.join(OUT_DIR, "model_race_gbdt.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([
                r["model"], r["kind"], f"{r['auc']:.6f}", f"{r['ci_low']:.6f}",
                f"{r['ci_high']:.6f}", f"{r['auc_minus_one_item']:+.6f}",
                f"{r['diff_low']:+.6f}", f"{r['diff_high']:+.6f}",
                r["beats_current"], r["diff_above_zero"], r["passes_rule"],
                f"{r['nn_auc']:.6f}", f"{r['auc_minus_nn']:+.6f}",
                f"{r['vs_nn_low']:+.6f}", f"{r['vs_nn_high']:+.6f}",
                r["beats_nn"], r["passes_rule_vs_nn"], r["notes"],
            ])

    # ---- out/model_race_gbdt_summary.txt -------------------------------
    models = [r for r in rows if r["kind"] == "model"]
    passers = [r for r in models if r["passes_rule"] == "yes"]
    passers_nn = [r for r in models if r["passes_rule_vs_nn"] == "yes"]
    best = max(models, key=lambda r: r["auc"])
    lines = [
        "Day 2 follow-up, round 2 - gradient boosted trees on the same rows,",
        "features and folds",
        f"Score column: {SCORE}; 60,343 person-question rows, 8,522 people, "
        "35 studies, 351 questions",
        "Same 57 features and same 5 folds by question as Day 2, Part B and "
        "model_race.py.",
        "Implementations: scikit-learn 1.6.1 (HistGradientBoostingClassifier,",
        "GradientBoostingClassifier) and CatBoost 1.2.10. LightGBM and XGBoost",
        "need the libomp library, which is not installed on this Mac, so they",
        "are not run.",
        f"Simple logistic model (current): AUC {cur_auc:.3f}",
        f"One earlier answer baseline: AUC {one_auc:.3f}",
        f"Small neural net (14-model check): AUC {nn_auc:.3f}",
        "",
        "HONEST RULE (same as model_race.py, fixed before the runs):",
        "  A new model can replace the simple logistic model only if",
        "    (a) its AUC is higher than the simple model's AUC, and",
        "    (b) the paired 95% range for AUC(new model) - AUC(one earlier",
        "        answer) lies fully above 0.",
        "  A new model can replace the small neural net only if",
        "    (a) its AUC is higher than the neural net's AUC, and",
        "    (b) the paired 95% range for AUC(new model) - AUC(neural net)",
        "        lies fully above 0.",
        "",
        f"{'model':<30} {'AUC':>5}  {'95% range':<15} {'minus one':>9}  "
        f"{'95% range':<17} {'vs net':>7}  {'95% range':<16} rule",
    ]
    for r in rows:
        if r["kind"] == "baseline":
            tag = "baseline"
        elif r["kind"] == "reference":
            tag = "reference"
        else:
            tag = "PASSES" if r["passes_rule"] == "yes" else "no"
        lines.append(
            f"{r['model']:<30} {r['auc']:>5.3f}  "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_minus_one_item']:>+9.3f}  "
            f"[{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]  "
            f"{r['auc_minus_nn']:>+7.3f}  "
            f"[{r['vs_nn_low']:+.3f}, {r['vs_nn_high']:+.3f}]  {tag}")
    lines += [
        "",
        "Gradient boosted tree models that pass the rule (beat the simple "
        "model and one earlier answer): "
        + (", ".join(r["model"] for r in passers) if passers else "none"),
        "Gradient boosted tree models that pass the rule against the neural "
        "net: "
        + (", ".join(r["model"] for r in passers_nn) if passers_nn else "none"),
        f"Highest AUC of the {len(models)} tree models: {best['model']} "
        f"({best['auc']:.3f}; minus one earlier answer "
        f"{best['auc_minus_one_item']:+.3f} "
        f"[{best['diff_low']:+.3f}, {best['diff_high']:+.3f}]; "
        f"minus neural net {best['auc_minus_nn']:+.3f} "
        f"[{best['vs_nn_low']:+.3f}, {best['vs_nn_high']:+.3f}])",
    ]
    if passers_nn:
        pick = max(passers_nn, key=lambda r: r["auc"])
        lines.append(f"Decision: use {pick['model']} (AUC {pick['auc']:.3f}). "
                     "Score and study-type checks: see "
                     "out/model_race_gbdt_by_subset_summary.txt.")
    elif passers:
        pick = max(passers, key=lambda r: r["auc"])
        lines.append(f"Decision: no tree model beats the small neural net "
                     f"(AUC {nn_auc:.3f}) by the rule. Best tree model: "
                     f"{pick['model']} (AUC {pick['auc']:.3f}). "
                     "The small neural net stays the best model.")
    else:
        lines.append("Decision: no tree model passes. Keep the simple "
                     "logistic model (ridge 1.0, AUC .537) unless a model "
                     "passes the rule.")
    lines += [
        "",
        "Notes:",
        "- All tree models use the same 57 features as model_race.py (question",
        "  facts + the person's other-answer pull features); raw values, no",
        "  standardisation needed.",
        "- The paired ranges use 1,000 bootstrap resamples over questions",
        "  (the same resample for the model, the one-item baseline and the",
        "  neural net).",
        "- 9 tree models were tried. The best of 9 can look a little better by",
        "  chance. That is why the rule was fixed before the runs.",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_gbdt_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}")


if __name__ == "__main__":
    main()
