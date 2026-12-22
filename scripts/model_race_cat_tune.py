#!/usr/bin/env python3
"""Day 2 follow-up, round 4: tune CatBoost on the same rows, features and folds.

Same 60,343 person-question rows, same 57 features, same 5 folds by
question and same score column as Part B, model_race.py,
model_race_gbdt.py and model_race_nn_tune.py.

CatBoost, depth 4 (300 trees, lr .05, l2 3) was the best model of round 2
(AUC .644). This script tries 32 more CatBoost settings, fixed before the
runs (no setting is chosen on the test folds; all 32 are reported):
  - tree depth 3 to 8, more trees and slower learning rates;
  - more or less L2 penalty, random strength, row subsampling, column
    subsampling, one-hot handling, Plain boosting and Lossguide growth
    (a tree that is not symmetric).
All settings use the same 57 features. Extra features were tried and did
not help (see scripts/model_race_extra_feat.py), so the feature set is
unchanged.

HONEST RULE (same as the earlier rounds, fixed before the runs):
  vs the simple logistic model (.537): a setting passes only if its AUC
    is higher and the paired 95% range (1,000 bootstrap resamples over
    questions) for AUC(setting) - AUC(one earlier answer, .519) lies
    fully above 0.
  vs CatBoost, depth 4 (the best model by the rule, .644): a setting
    replaces it only if its AUC is higher and the paired 95% range for
    AUC(setting) - AUC(CatBoost, depth 4) lies fully above 0; and, as in
    round 3, it also has to beat the tuned neural net (128 units, 600
    steps, .647) by the same rule (checked in the next step if needed).

Run from the project root (needs catboost):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_cat_tune.py

Uses 4 worker processes (2 threads each). Writes (out/):
    model_race_cat_tune.csv         one row per setting
    model_race_cat_tune_summary.txt the numbers to quote
"""
import csv
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402

try:
    from catboost import CatBoostClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"This script needs catboost ({exc})")

OUT_DIR = "out"
N_BOOT = 1000
SEED_BASE = pb.SEED % (2 ** 31 - 1)
N_WORKERS = 4
THREADS = 2
NAME_ONE = "one earlier answer"
NAME_SIMPLE = "simple logistic model (ridge 1.0)"
NAME_REF = "CatBoost, depth 4 (round 2 best)"
BASE = dict(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3.0)

# 32 settings, fixed before the runs. Each dict is added to BASE.
CONFIGS = [
    ("d3, 300 trees, lr .05", dict(depth=3)),
    ("d3, 600 trees, lr .05", dict(iterations=600, depth=3)),
    ("d4, 600 trees, lr .05", dict(iterations=600)),
    ("d4, 900 trees, lr .03", dict(iterations=900, learning_rate=0.03)),
    ("d4, 1500 trees, lr .02", dict(iterations=1500, learning_rate=0.02)),
    ("d5, 300 trees, lr .05", dict(depth=5)),
    ("d5, 600 trees, lr .05", dict(iterations=600, depth=5)),
    ("d5, 900 trees, lr .03", dict(iterations=900, depth=5, learning_rate=0.03)),
    ("d5, 1500 trees, lr .02", dict(iterations=1500, depth=5, learning_rate=0.02)),
    ("d6, 300 trees, lr .05", dict(depth=6)),
    ("d6, 600 trees, lr .03", dict(iterations=600, depth=6, learning_rate=0.03)),
    ("d6, 900 trees, lr .03", dict(iterations=900, depth=6, learning_rate=0.03)),
    ("d6, 1500 trees, lr .02", dict(iterations=1500, depth=6, learning_rate=0.02)),
    ("d7, 300 trees, lr .05", dict(depth=7)),
    ("d7, 600 trees, lr .03", dict(iterations=600, depth=7, learning_rate=0.03)),
    ("d8, 300 trees, lr .05", dict(depth=8)),
    ("d8, 600 trees, lr .03", dict(iterations=600, depth=8, learning_rate=0.03)),
    ("d6, 600 trees, lr .03, l2 6", dict(iterations=600, depth=6, learning_rate=0.03, l2_leaf_reg=6.0)),
    ("d6, 600 trees, lr .03, l2 10", dict(iterations=600, depth=6, learning_rate=0.03, l2_leaf_reg=10.0)),
    ("d6, 600 trees, lr .03, random_strength 2", dict(iterations=600, depth=6, learning_rate=0.03, random_strength=2.0)),
    ("d6, 600 trees, lr .03, random_strength 4", dict(iterations=600, depth=6, learning_rate=0.03, random_strength=4.0)),
    ("d6, 600 trees, lr .03, subsample .7", dict(iterations=600, depth=6, learning_rate=0.03, bootstrap_type="Bernoulli", subsample=0.7)),
    ("d6, 600 trees, lr .03, subsample .9", dict(iterations=600, depth=6, learning_rate=0.03, bootstrap_type="Bernoulli", subsample=0.9)),
    ("d6, 600 trees, lr .03, rsm .7", dict(iterations=600, depth=6, learning_rate=0.03, rsm=0.7)),
    ("d6, 600 trees, lr .03, rsm .85", dict(iterations=600, depth=6, learning_rate=0.03, rsm=0.85)),
    ("d4, 600 trees, lr .05, l2 10", dict(iterations=600, l2_leaf_reg=10.0)),
    ("d4, 600 trees, lr .05, subsample .8", dict(iterations=600, bootstrap_type="Bernoulli", subsample=0.8)),
    ("d6, 600 trees, lr .03, one_hot 255", dict(iterations=600, depth=6, learning_rate=0.03, one_hot_max_size=255)),
    ("d6, 600 trees, lr .03, Plain boosting", dict(iterations=600, depth=6, learning_rate=0.03, boosting_type="Plain")),
    ("d6, 600 trees, lr .03, Lossguide 32 leaves", dict(iterations=600, depth=6, learning_rate=0.03, grow_policy="Lossguide", max_leaves=32, min_data_in_leaf=100)),
    ("d6, 600 trees, lr .03, Bayesian .8", dict(iterations=600, depth=6, learning_rate=0.03, bootstrap_type="Bayesian", bagging_temperature=1.0)),
    ("d5, 600 trees, lr .05, subsample .8, rsm .7", dict(iterations=600, depth=5, bootstrap_type="Bernoulli", subsample=0.8, rsm=0.7)),
]

_CACHE = {}


def _load():
    """Build the folds once per process (train/test rows, labels, refs)."""
    if _CACHE:
        return _CACHE
    import model_race as mr
    cells, y, qid, folds = mr.make_folds()
    one_item = np.zeros(len(y))
    for fd in folds:
        one_item[fd["te"]] = fd["oi_te"]
    _CACHE.update(y=y, qid=qid, folds=folds, one_item=one_item)
    return _CACHE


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


def run_job(i):
    """Worker: fit one setting on 5 folds and run the paired bootstrap."""
    t0 = time.time()
    d = _load()
    y, qid, folds = d["y"], d["qid"], d["folds"]
    n = len(y)
    if "ref" not in d:
        simple = np.zeros(n)
        ref = np.zeros(n)
        for fd in folds:
            import model_race as mr
            simple[fd["te"]] = mr.logistic_full(fd, 1.0)
            m = CatBoostClassifier(
                loss_function="Logloss", verbose=False, allow_writing_files=False,
                thread_count=THREADS, random_seed=SEED_BASE + fd["f"], **BASE)
            m.fit(fd["Xtr"], fd["ytr"])
            ref[fd["te"]] = m.predict_proba(fd["Xte"])[:, 1]
        d["simple"] = simple
        d["ref"] = ref
    refs = {"one": d["one_item"], "simple": d["simple"], "ref": d["ref"]}
    name, over = CONFIGS[i]
    kw = dict(BASE)
    kw.update(over)
    pred = np.zeros(n)
    fold_aucs = []
    for fd in folds:
        m = CatBoostClassifier(
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=THREADS, random_seed=SEED_BASE + fd["f"], **kw)
        m.fit(fd["Xtr"], fd["ytr"])
        pred[fd["te"]] = m.predict_proba(fd["Xte"])[:, 1]
        fold_aucs.append(pb.auc(y[fd["te"]], pred[fd["te"]]))
    assert np.all(np.isfinite(pred))
    a = pb.auc(y, pred)
    ci_low, ci_high, diff = bootstrap_multi(y, pred, refs, qid)
    one_low, one_high = diff["one"]
    ref_low, ref_high = diff["ref"]
    s_low, s_high = diff["simple"]
    auc_one = pb.auc(y, d["one_item"])
    auc_simple = pb.auc(y, d["simple"])
    auc_ref = pb.auc(y, d["ref"])
    passes_simple = (a > auc_simple + 1e-12) and one_low > 0.0
    beats_ref = a > auc_ref + 1e-12
    passes_ref = beats_ref and ref_low > 0.0
    return {
        "i": i, "setting": name, "over": over,
        "auc": a, "ci_low": ci_low, "ci_high": ci_high,
        "auc_minus_one": a - auc_one, "one_low": one_low, "one_high": one_high,
        "auc_minus_simple": a - auc_simple, "simple_low": s_low, "simple_high": s_high,
        "auc_minus_ref": a - auc_ref, "ref_low": ref_low, "ref_high": ref_high,
        "beats_ref": "yes" if beats_ref else "no",
        "passes_rule_simple": "yes" if passes_simple else "no",
        "passes_rule_ref": "yes" if passes_ref else "no",
        "fold_aucs": fold_aucs, "seconds": time.time() - t0,
    }


def over_txt(over):
    return "; ".join(f"{k}={v}" for k, v in over.items())


def main():
    cells, y, qid, folds = __import__("model_race").make_folds()
    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="", encoding="utf-8") as f:
        simple_ref = next(float(r["auc"]) for r in csv.DictReader(f)
                          if r["subset"] == "all" and r["score"] == "score")
    with open(os.path.join(OUT_DIR, "model_race_gbdt.csv"), newline="", encoding="utf-8") as f:
        gbdt_rows = list(csv.DictReader(f))
    cat_ref = next(float(r["auc"]) for r in gbdt_rows if r["model"] == "CatBoost, depth 4")
    one_ref = float(next(r["auc"] for r in gbdt_rows if r["model"] == "one earlier answer"))

    # Reference values on this run's folds (recomputed in the workers).
    one_item = np.zeros(len(y))
    for fd in folds:
        one_item[fd["te"]] = fd["oi_te"]

    t0 = time.time()
    # Check every setting's options on a tiny sample first (a bad option
    # must not throw away the whole run).
    Xsmall = folds[0]["Xtr"][:300]
    ysmall = folds[0]["ytr"][:300]
    for name, over in CONFIGS:
        kw = dict(BASE)
        kw.update(over, iterations=2)
        CatBoostClassifier(loss_function="Logloss", verbose=False,
                           allow_writing_files=False, thread_count=1, **kw).fit(
            Xsmall, ysmall)
    print(f"  option check OK for all {len(CONFIGS)} settings", flush=True)
    with ProcessPoolExecutor(max_workers=N_WORKERS,
                             mp_context=get_context("spawn")) as ex:
        futures = [ex.submit(run_job, i) for i in range(len(CONFIGS))]
        results = []
        for fu in futures:
            r = fu.result()
            results.append(r)
            print(f"  done {r['setting']:<44} AUC {r['auc']:.4f}  ({r['seconds']:.0f}s)",
                  flush=True)
    results.sort(key=lambda r: r["i"])

    # Check the reference CatBoost matches round 2 (same folds).
    simple = np.zeros(len(y))
    ref = np.zeros(len(y))
    import model_race as mr
    for fd in folds:
        simple[fd["te"]] = mr.logistic_full(fd, 1.0)
        m = CatBoostClassifier(
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=4, random_seed=SEED_BASE + fd["f"], **BASE)
        m.fit(fd["Xtr"], fd["ytr"])
        ref[fd["te"]] = m.predict_proba(fd["Xte"])[:, 1]
    auc_one = pb.auc(y, one_item)
    auc_simple = pb.auc(y, simple)
    auc_ref = pb.auc(y, ref)
    assert abs(auc_simple - simple_ref) < 5e-5, (auc_simple, simple_ref)
    assert abs(auc_ref - cat_ref) < 5e-5, (auc_ref, cat_ref)
    assert abs(auc_one - one_ref) < 5e-5, (auc_one, one_ref)
    print(f"  references: one-item {auc_one:.4f}, simple {auc_simple:.4f}, "
          f"CatBoost depth 4 {auc_ref:.4f}", flush=True)

    # Paired bootstrap for the reference row itself.
    ci_low, ci_high, diff = bootstrap_multi(y, ref, {
        "one": one_item, "simple": simple, "ref": ref}, qid)
    ref_row = {
        "i": -1, "setting": NAME_REF, "over": dict(BASE),
        "auc": auc_ref, "ci_low": ci_low, "ci_high": ci_high,
        "auc_minus_one": auc_ref - auc_one, "one_low": diff["one"][0], "one_high": diff["one"][1],
        "auc_minus_simple": auc_ref - auc_simple, "simple_low": diff["simple"][0], "simple_high": diff["simple"][1],
        "auc_minus_ref": 0.0, "ref_low": 0.0, "ref_high": 0.0,
        "beats_ref": "no", "passes_rule_simple": "yes", "passes_rule_ref": "no",
        "fold_aucs": [pb.auc(y[fd["te"]], ref[fd["te"]]) for fd in folds],
        "seconds": 0.0, "kind": "reference",
    }
    for r in results:
        r["kind"] = "model"
    rows = [ref_row] + results

    for r in results:
        print(f"  {r['setting']:<44} AUC {r['auc']:.4f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
              f"vs one {r['auc_minus_one']:+.3f} [{r['one_low']:+.3f}, {r['one_high']:+.3f}]  "
              f"vs ref {r['auc_minus_ref']:+.3f} [{r['ref_low']:+.3f}, {r['ref_high']:+.3f}]  "
              f"{'PASSES vs ref' if r['passes_rule_ref'] == 'yes' else ''} ({r['seconds']:.0f}s)",
              flush=True)

    # ---- out/model_race_cat_tune.csv ------------------------------------
    cols = ["setting", "kind", "params", "auc", "ci_low", "ci_high",
            "auc_minus_one", "one_low", "one_high",
            "auc_minus_simple", "simple_low", "simple_high",
            "auc_minus_ref", "ref_low", "ref_high",
            "beats_ref", "passes_rule_simple", "passes_rule_ref",
            "fold_aucs", "seconds"]
    csv_path = os.path.join(OUT_DIR, "model_race_cat_tune.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([
                r["setting"], r["kind"], over_txt(r["over"]),
                f"{r['auc']:.6f}", f"{r['ci_low']:.6f}", f"{r['ci_high']:.6f}",
                f"{r['auc_minus_one']:+.6f}", f"{r['one_low']:+.6f}", f"{r['one_high']:+.6f}",
                f"{r['auc_minus_simple']:+.6f}", f"{r['simple_low']:+.6f}", f"{r['simple_high']:+.6f}",
                f"{r['auc_minus_ref']:+.6f}", f"{r['ref_low']:+.6f}", f"{r['ref_high']:+.6f}",
                r["beats_ref"], r["passes_rule_simple"], r["passes_rule_ref"],
                " ".join(f"{a:.4f}" for a in r["fold_aucs"]),
                f"{r['seconds']:.1f}",
            ])

    # ---- out/model_race_cat_tune_summary.txt ---------------------------
    models = [r for r in results]
    pass_simple = [r for r in models if r["passes_rule_simple"] == "yes"]
    pass_ref = [r for r in models if r["passes_rule_ref"] == "yes"]
    best = max(models, key=lambda r: r["auc"])
    lines = [
        "Day 2 follow-up, round 4 - tuning CatBoost on the same rows, features",
        "and folds, every setting against CatBoost, depth 4 (round 2 best)",
        "Score column: score; 60,343 person-question rows, 8,522 people, "
        "35 studies, 351 questions",
        "Same 57 features and same 5 folds by question as Day 2, Part B, "
        "model_race.py, model_race_gbdt.py and model_race_nn_tune.py.",
        "Extra feature ideas (anchor value, absolute gap, question size, "
        "anchor count, share of other questions in the top third) were tried",
        "and did not help (base .644 vs .634 to .644), so the 57 features stay.",
        f"Simple logistic model: AUC {auc_simple:.4f}",
        f"One earlier answer baseline: AUC {auc_one:.4f}",
        f"CatBoost, depth 4 (round 2 best): AUC {auc_ref:.4f}",
        "Tuned neural net (round 3 best): AUC .646507 (for reference)",
        f"32 CatBoost settings, fixed before the runs, 300 trees (base): "
        "depth 4, lr .05, l2 3.",
        "",
        "HONEST RULE (same as the earlier rounds, fixed before the runs):",
        "  vs the simple logistic model (.537): a setting passes only if its",
        "    AUC is higher and the paired 95% range for AUC(setting) -",
        "    AUC(one earlier answer, .519) lies fully above 0.",
        "  vs CatBoost, depth 4 (.644): a setting replaces it only if its AUC",
        "    is higher and the paired 95% range for AUC(setting) -",
        "    AUC(CatBoost, depth 4) lies fully above 0.",
        "",
        f"{'setting':<44} {'AUC':>5}  {'95% range':<15} {'vs one [95% range]':<26} "
        f"{'vs depth 4 [95% range]':<26} rule",
    ]
    for r in rows:
        if r["kind"] == "reference":
            tag = "reference"
        elif r["passes_rule_ref"] == "yes":
            tag = "PASSES vs depth 4"
        elif r["passes_rule_simple"] == "yes":
            tag = "vs simple only"
        else:
            tag = "no"
        lines.append(
            f"{r['setting']:<44} {r['auc']:>5.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_minus_one']:>+7.3f} [{r['one_low']:+.3f}, {r['one_high']:+.3f}]  "
            f"{r['auc_minus_ref']:>+7.3f} [{r['ref_low']:+.3f}, {r['ref_high']:+.3f}]  {tag}")
    lines += [
        "",
        f"Settings that pass the rule vs the simple model: {len(pass_simple)} of {len(models)}",
        f"Settings that pass the rule vs CatBoost, depth 4: {len(pass_ref)} of {len(models)}"
        + ((" (" + ", ".join(f"{r['setting']} ({r['auc']:.3f})" for r in pass_ref) + ")")
           if pass_ref else ""),
        f"Highest AUC of the 32 settings: {best['setting']} ({best['auc']:.3f}; "
        f"minus one earlier answer {best['auc_minus_one']:+.3f} "
        f"[{best['one_low']:+.3f}, {best['one_high']:+.3f}]; "
        f"minus depth 4 {best['auc_minus_ref']:+.3f} "
        f"[{best['ref_low']:+.3f}, {best['ref_high']:+.3f}])",
    ]
    if pass_ref:
        pick = max(pass_ref, key=lambda r: r["auc"])
        lines.append(f"Decision: {pick['setting']} (AUC {pick['auc']:.3f}) replaces "
                     "CatBoost, depth 4 by the rule. Check it against the tuned "
                     "neural net and on the 4 scores and 3 study types next.")
    else:
        lines.append(f"Decision: no CatBoost setting beats CatBoost, depth 4 "
                     f"(AUC {auc_ref:.3f}) by the rule. CatBoost, depth 4 stays "
                     f"the best model by the rule. Best point AUC: {best['setting']} "
                     f"({best['auc']:.3f}), not clearly higher.")
    lines += [
        "",
        "Notes:",
        "- All 32 settings use the same 57 features, the same rows and the same",
        "  5 folds by question. Nothing was chosen on the test folds.",
        "- The paired ranges use 1,000 bootstrap resamples over questions (the",
        "  same resample for the setting, the one-item baseline, the simple",
        "  model and CatBoost, depth 4).",
        "- 32 settings were tried. The best of 32 can look a little better by",
        "  chance, and the settings were compared on the same 5 folds. That is",
        "  why the rule was fixed before the runs, and why the chosen setting",
        "  still needs a check on other scores and study types.",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_cat_tune_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
