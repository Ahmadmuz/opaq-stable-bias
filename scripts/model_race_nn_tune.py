#!/usr/bin/env python3
"""Day 2 follow-up, round 3: tune the small neural net and compare every
setting with CatBoost, depth 4, on the same rows, features and folds.

Same 60,343 person-question rows, same 57 features, same 5 folds by
question and same score column as Part B, model_race.py and
model_race_gbdt.py.

The net is the same function as in model_race.py (mr.neural_net):
1 hidden layer, tanh, Adam, lr 0.01, weight decay 1e-3. Only two settings
change: the number of hidden units and the number of training steps.

15 settings, fixed before the runs (no tuning on the test folds, all
reported): hidden units 8, 16, 32, 64, 128 x steps 120, 300, 600.
The untuned net of the 14-model check (8 units, 120 steps, AUC .619) is
one of the 15.

HONEST RULE (the same as model_race.py and model_race_gbdt.py, fixed
before the runs):
  vs the simple logistic model (.537): a setting passes only if its AUC is
    higher and the paired 95% range (1,000 bootstrap resamples over
    questions) for AUC(setting) - AUC(one earlier answer, .519) lies fully
    above 0.
  vs CatBoost, depth 4 (.644): a setting replaces CatBoost only if its AUC
    is higher and the paired 95% range for AUC(setting) - AUC(CatBoost)
    lies fully above 0.

Run from the project root (needs catboost for the CatBoost reference):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_nn_tune.py

Writes (out/):
    model_race_nn_tune.csv         one row per setting + 3 references
    model_race_nn_tune_summary.txt the numbers to quote
"""
import csv
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

try:
    from catboost import CatBoostClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"This script needs catboost ({exc})")

OUT_DIR = "out"
N_BOOT = 1000
SEED_BASE = pb.SEED % (2 ** 31 - 1)
HIDDEN = (8, 16, 32, 64, 128)
STEPS = (120, 300, 600)
LR = 0.01
L2 = 1e-3
NAME_ONE = "one earlier answer"
NAME_SIMPLE = "simple logistic model (ridge 1.0)"
NAME_CAT = "CatBoost, depth 4"


def nn_name(h, t):
    return f"neural net, {h} units, {t} steps"


def bootstrap_multi(y, pred, refs, qid, n_boot=N_BOOT, seed=pb.SEED):
    """Paired bootstrap over questions: 95% range for the AUC and for
    AUC(pred) - AUC(ref) for every reference in refs (same resamples)."""
    rng = random.Random(seed)
    keys = sorted(set(qid))
    groups = defaultdict(list)
    for i, q in enumerate(qid):
        groups[q].append(i)
    groups = {q: np.array(v, dtype=int) for q, v in groups.items()}
    names = list(refs)
    vals = []
    diffs = {k: [] for k in names}
    for _ in range(n_boot):
        pick = rng.choices(keys, k=len(keys))
        idx = np.concatenate([groups[q] for q in pick])
        a = pb.auc(y[idx], pred[idx])
        if a is None:
            continue
        r_aucs = {k: pb.auc(y[idx], refs[k][idx]) for k in names}
        if any(v is None for v in r_aucs.values()):
            continue
        vals.append(a)
        for k in names:
            diffs[k].append(a - r_aucs[k])
    vals.sort()
    m = len(vals)
    ci_low = vals[int(0.025 * (m - 1))]
    ci_high = vals[int(0.975 * (m - 1))]
    out = {}
    for k in names:
        d = sorted(diffs[k])
        md = len(d)
        out[k] = (d[int(0.025 * (md - 1))], d[int(0.975 * (md - 1))])
    return ci_low, ci_high, out


def main():
    cells, y, qid, folds = mr.make_folds()

    # Reference AUCs to reproduce from the earlier runs (same folds check).
    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="",
              encoding="utf-8") as f:
        simple_ref = next(float(r["auc"]) for r in csv.DictReader(f)
                          if r["subset"] == "all" and r["score"] == "score")
    with open(os.path.join(OUT_DIR, "model_race.csv"), newline="",
              encoding="utf-8") as f:
        race = {r["model"]: r for r in csv.DictReader(f)}
    orig_ref = float(race["small neural net (8 hidden units)"]["auc"])
    one_ref = float(race["one earlier answer"]["auc"])
    with open(os.path.join(OUT_DIR, "model_race_gbdt.csv"), newline="",
              encoding="utf-8") as f:
        cat_ref = next(float(r["auc"]) for r in csv.DictReader(f)
                       if r["model"] == "CatBoost, depth 4")

    # References and the 15 net settings on the same folds.
    simple = np.zeros(len(y))
    cat = np.zeros(len(y))
    one_item = np.zeros(len(y))
    for fd in folds:
        simple[fd["te"]] = mr.logistic_full(fd, 1.0)
        m = CatBoostClassifier(
            iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3.0,
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=4, random_seed=SEED_BASE + fd["f"])
        m.fit(fd["Xtr"], fd["ytr"])
        cat[fd["te"]] = m.predict_proba(fd["Xte"])[:, 1]
        one_item[fd["te"]] = fd["oi_te"]
    assert abs(pb.auc(y, simple) - simple_ref) < 5e-5
    assert abs(pb.auc(y, cat) - cat_ref) < 5e-5
    assert abs(pb.auc(y, one_item) - one_ref) < 5e-5
    print(f"  references: one-item {pb.auc(y, one_item):.4f}, "
          f"simple {pb.auc(y, simple):.4f}, CatBoost {pb.auc(y, cat):.4f}",
          flush=True)

    preds = {}
    for h in HIDDEN:
        for t in STEPS:
            t0 = time.time()
            pred = np.zeros(len(y))
            for fd in folds:
                pred[fd["te"]] = mr.neural_net(fd, hidden=h, iters=t, lr=LR, l2=L2)
            assert np.all(np.isfinite(pred))
            preds[(h, t)] = pred
            print(f"  fitted {nn_name(h, t):<32} AUC {pb.auc(y, pred):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    orig = preds[(8, 120)]
    assert abs(pb.auc(y, orig) - orig_ref) < 5e-5, pb.auc(y, orig)

    refs = {"one": one_item, "cat": cat, "orig": orig}
    rows = []

    def add(name, kind, pred, h=None, t=None):
        a = pb.auc(y, pred)
        ci_low, ci_high, d = bootstrap_multi(y, pred, refs, qid)
        one_low, one_high = d["one"]
        cat_low, cat_high = d["cat"]
        net_low, net_high = d["orig"]
        beats_simple = a > pb.auc(y, simple) + 1e-12
        passes_simple = kind == "model" and beats_simple and one_low > 0.0
        beats_cat = a > pb.auc(y, cat) + 1e-12
        passes_cat = kind == "model" and beats_cat and cat_low > 0.0
        rows.append({
            "model": name, "kind": kind, "hidden": h, "iters": t,
            "auc": a, "ci_low": ci_low, "ci_high": ci_high,
            "auc_minus_one": a - pb.auc(y, one_item),
            "diff_one_low": one_low, "diff_one_high": one_high,
            "auc_minus_cat": a - pb.auc(y, cat),
            "diff_cat_low": cat_low, "diff_cat_high": cat_high,
            "auc_minus_net": a - pb.auc(y, orig),
            "diff_net_low": net_low, "diff_net_high": net_high,
            "beats_simple": "yes" if beats_simple else "no",
            "passes_rule_simple": ("yes" if passes_simple else "no")
            if kind == "model" else "",
            "beats_catboost": "yes" if beats_cat else "no",
            "passes_rule_catboost": ("yes" if passes_cat else "no")
            if kind == "model" else "",
        })
        print(f"  {name:<34} AUC {a:.3f} [{ci_low:.3f}, {ci_high:.3f}]  "
              f"minus one {a - pb.auc(y, one_item):+.3f} [{one_low:+.3f}, {one_high:+.3f}]  "
              f"vs CatBoost {a - pb.auc(y, cat):+.3f} [{cat_low:+.3f}, {cat_high:+.3f}]"
              + ("  PASSES vs simple" if passes_simple else "")
              + ("  PASSES vs CatBoost" if passes_cat else ""), flush=True)

    add(NAME_ONE, "baseline", one_item)
    add(NAME_SIMPLE, "reference", simple)
    add(NAME_CAT, "reference", cat)
    for h in HIDDEN:
        for t in STEPS:
            add(nn_name(h, t), "model", preds[(h, t)], h=h, t=t)

    # ---- out/model_race_nn_tune.csv ------------------------------------
    cols = ["model", "kind", "hidden", "iters", "auc", "ci_low", "ci_high",
            "auc_minus_one", "diff_one_low", "diff_one_high",
            "auc_minus_cat", "diff_cat_low", "diff_cat_high",
            "auc_minus_net", "diff_net_low", "diff_net_high",
            "beats_simple", "passes_rule_simple", "beats_catboost",
            "passes_rule_catboost"]
    csv_path = os.path.join(OUT_DIR, "model_race_nn_tune.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([
                r["model"], r["kind"],
                "" if r["hidden"] is None else r["hidden"],
                "" if r["iters"] is None else r["iters"],
                f"{r['auc']:.6f}", f"{r['ci_low']:.6f}", f"{r['ci_high']:.6f}",
                f"{r['auc_minus_one']:+.6f}", f"{r['diff_one_low']:+.6f}",
                f"{r['diff_one_high']:+.6f}", f"{r['auc_minus_cat']:+.6f}",
                f"{r['diff_cat_low']:+.6f}", f"{r['diff_cat_high']:+.6f}",
                f"{r['auc_minus_net']:+.6f}", f"{r['diff_net_low']:+.6f}",
                f"{r['diff_net_high']:+.6f}", r["beats_simple"],
                r["passes_rule_simple"], r["beats_catboost"],
                r["passes_rule_catboost"],
            ])

    # ---- out/model_race_nn_tune_summary.txt ----------------------------
    models = [r for r in rows if r["kind"] == "model"]
    pass_simple = [r for r in models if r["passes_rule_simple"] == "yes"]
    pass_cat = [r for r in models if r["passes_rule_catboost"] == "yes"]
    best = max(models, key=lambda r: r["auc"])
    cat_auc = pb.auc(y, cat)
    lines = [
        "Day 2 follow-up, round 3 - tuning the small neural net, every setting",
        "against CatBoost, depth 4",
        "Score column: score; 60,343 person-question rows, 8,522 people, "
        "35 studies, 351 questions",
        "Same 57 features and same 5 folds by question as Day 2, Part B, "
        "model_race.py and model_race_gbdt.py.",
        "Net: 1 hidden layer, tanh, Adam, lr 0.01, weight decay 1e-3 (same as",
        "the 14-model check). Only hidden units and training steps change.",
        f"15 settings, fixed before the runs: hidden units {', '.join(str(h) for h in HIDDEN)}"
        f" x steps {', '.join(str(t) for t in STEPS)}.",
        "The untuned net of the 14-model check (8 units, 120 steps) is one of "
        "the 15.",
        f"Simple logistic model (current): AUC {pb.auc(y, simple):.3f}",
        f"One earlier answer baseline: AUC {pb.auc(y, one_item):.3f}",
        f"CatBoost, depth 4 (best model of round 2): AUC {cat_auc:.3f}",
        "",
        "HONEST RULE (same as model_race.py and model_race_gbdt.py, fixed "
        "before the runs):",
        "  vs the simple logistic model (.537): a setting passes only if its",
        "    AUC is higher and the paired 95% range for AUC(setting) -",
        "    AUC(one earlier answer, .519) lies fully above 0.",
        "  vs CatBoost, depth 4 (.644): a setting replaces CatBoost only if its",
        "    AUC is higher and the paired 95% range for AUC(setting) -",
        "    AUC(CatBoost) lies fully above 0.",
        "",
        f"{'setting':<32} {'AUC':>5}  {'95% range':<15} {'vs one [95% range]':<26} "
        f"{'vs CatBoost [95% range]':<26} {'vs untuned net':>13} rule",
    ]
    for r in models:
        tag = []
        if r["passes_rule_simple"] == "yes":
            tag.append("passes vs simple")
        if r["passes_rule_catboost"] == "yes":
            tag.append("BEATS CATBOOST")
        lines.append(
            f"{r['model']:<32} {r['auc']:>5.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_minus_one']:>+7.3f} [{r['diff_one_low']:+.3f}, {r['diff_one_high']:+.3f}]  "
            f"{r['auc_minus_cat']:>+7.3f} [{r['diff_cat_low']:+.3f}, {r['diff_cat_high']:+.3f}]  "
            f"{r['auc_minus_net']:>+7.3f}       "
            + ("; ".join(tag) if tag else "no"))
    lines += [
        "",
        f"Settings that pass the rule vs the simple model: {len(pass_simple)} of {len(models)}",
        f"Settings that pass the rule vs CatBoost, depth 4: {len(pass_cat)} of {len(models)}"
        + ((" (" + ", ".join(f"{r['model']} ({r['auc']:.3f})" for r in pass_cat) + ")")
           if pass_cat else ""),
        f"Highest AUC of the 15 settings: {best['model']} ({best['auc']:.3f}; "
        f"minus one earlier answer {best['auc_minus_one']:+.3f} "
        f"[{best['diff_one_low']:+.3f}, {best['diff_one_high']:+.3f}]; "
        f"minus CatBoost {best['auc_minus_cat']:+.3f} "
        f"[{best['diff_cat_low']:+.3f}, {best['diff_cat_high']:+.3f}])",
    ]
    if pass_cat:
        pick = max(pass_cat, key=lambda r: r["auc"])
        lines.append(f"Decision: {pick['model']} (AUC {pick['auc']:.3f}) replaces "
                     "CatBoost by the rule. It still needs the score and "
                     "study-type checks.")
    else:
        lines.append(f"Decision: no neural-net setting beats CatBoost, depth 4 "
                     f"(AUC {cat_auc:.3f}) by the rule. CatBoost stays the best "
                     "model.")
    lines += [
        "",
        "Notes:",
        "- All 15 settings use the same 57 features, the same rows and the same",
        "  5 folds by question. Nothing was chosen on the test folds.",
        "- The paired ranges use 1,000 bootstrap resamples over questions (the",
        "  same resample for the setting, the one-item baseline, CatBoost and",
        "  the untuned net).",
        "- 15 settings were tried. The best of 15 can look a little better by",
        "  chance. That is why the rule was fixed before the runs.",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_nn_tune_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}")


if __name__ == "__main__":
    main()
