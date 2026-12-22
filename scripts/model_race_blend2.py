#!/usr/bin/env python3
"""Day 2 follow-up, round 6: more blends of CatBoost and the tuned net.

Round 5 showed that a 50/50 probability average of CatBoost (depth 5,
300 trees, 5 seeds) and the tuned net (128 units, 600 steps) reaches
AUC .654, the best point AUC so far. It does not pass the rule vs
CatBoost, depth 4 (gap +.010 [-.001, +.022]). This round tries 6 more
blends, fixed before the run and all reported:
  C1  0.6 x CatBoost (5 seeds) + 0.4 x tuned net  (probabilities)
  C2  0.4 x CatBoost (5 seeds) + 0.6 x tuned net  (probabilities)
  C3  log-odds (logit) average 0.5 / 0.5 of the same two
  C4  log-odds average 0.4 CatBoost + 0.6 tuned net
  C5  equal probability average of CatBoost (5 seeds), tuned net and
      the simple logistic model (3 models)
  C6  equal probability average of CatBoost (5 seeds), tuned net and
      the round-2 hist GBDT (31 leaves, 200 trees) (3 models)

Same 60,343 rows, 57 features, 5 folds by question and score column as
Part B and every earlier round. Nothing is fitted on the test folds.

HONEST RULE (same as the earlier rounds, fixed before the run):
  vs CatBoost, depth 4 (the best model by the rule, .644): a candidate
    replaces it only if its AUC is higher and the paired 95% range
    (1,000 bootstrap resamples over questions) for
    AUC(candidate) - AUC(CatBoost, depth 4) lies fully above 0.
  vs the tuned net (.647): the same test is reported. A candidate counts
    as the new best only if it also has a higher AUC than the tuned net.

Run from the project root (needs catboost, scikit-learn):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_blend2.py

Writes (out/):
    model_race_blend2.csv         one row per candidate + references
    model_race_blend2_summary.txt the numbers to quote
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402
import model_race as mr  # noqa: E402
from model_race_cat_tune import (  # noqa: E402
    BASE, SEED_BASE, NAME_ONE, NAME_REF, bootstrap_multi)

try:
    from catboost import CatBoostClassifier  # noqa: E402
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"This script needs catboost and scikit-learn ({exc})")

OUT_DIR = "out"
BEST = dict(BASE, depth=5)          # d5, 300 trees, lr .05, l2 3
BEST_NAME = "CatBoost, d5, 300 trees, lr .05"
NET_KW = dict(hidden=128, iters=600, lr=0.01, l2=1e-3)
NET_NAME = "tuned neural net (128 units, 600 steps)"
N_SEEDS = 5


def cat_oof(folds, n, kw, seed):
    pred = np.zeros(n)
    for fd in folds:
        m = CatBoostClassifier(
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=8, random_seed=seed + fd["f"], **kw)
        m.fit(fd["Xtr"], fd["ytr"])
        pred[fd["te"]] = m.predict_proba(fd["Xte"])[:, 1]
    return pred


def hist_oof(folds, n):
    pred = np.zeros(n)
    for fd in folds:
        m = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
            random_state=SEED_BASE + fd["f"])
        m.fit(fd["Xtr"], fd["ytr"])
        pred[fd["te"]] = m.predict_proba(fd["Xte"])[:, 1]
    return pred


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def main():
    t0 = time.time()
    cells, y, qid, folds = mr.make_folds()
    n = len(y)
    one_item = np.zeros(n)
    for fd in folds:
        one_item[fd["te"]] = fd["oi_te"]
    simple = np.zeros(n)
    for fd in folds:
        simple[fd["te"]] = mr.logistic_full(fd, 1.0)

    with open(os.path.join(OUT_DIR, "model_race_gbdt.csv"), newline="",
              encoding="utf-8") as f:
        gbdt = {r["model"]: float(r["auc"]) for r in csv.DictReader(f)}
    with open(os.path.join(OUT_DIR, "model_race_nn_tune.csv"), newline="",
              encoding="utf-8") as f:
        net_file = next(float(r["auc"]) for r in csv.DictReader(f)
                        if r["model"] == "neural net, 128 units, 600 steps")
    print("  fitting CatBoost depth 4 reference...", flush=True)
    cat_ref = cat_oof(folds, n, BASE, SEED_BASE)
    assert abs(pb.auc(y, cat_ref) - gbdt["CatBoost, depth 4"]) < 5e-5
    print("  fitting CatBoost depth 5 (5 seeds)...", flush=True)
    seed_preds = [cat_oof(folds, n, BEST, SEED_BASE)]
    for s in range(1, N_SEEDS):
        seed_preds.append(cat_oof(folds, n, BEST, SEED_BASE + 1000 * s))
    cat5 = np.mean(seed_preds, axis=0)
    print("  fitting tuned neural net (128 units, 600 steps)...", flush=True)
    net = np.zeros(n)
    for fd in folds:
        net[fd["te"]] = mr.neural_net(fd, **NET_KW)
    assert abs(pb.auc(y, net) - net_file) < 5e-5, (pb.auc(y, net), net_file)
    print("  fitting hist GBDT (31 leaves, 200 trees)...", flush=True)
    hist = hist_oof(folds, n)
    assert abs(pb.auc(y, hist) - gbdt["hist GBDT, 31 leaves"]) < 5e-5, (
        pb.auc(y, hist), gbdt["hist GBDT, 31 leaves"])
    print(f"  references: one {pb.auc(y, one_item):.4f}, simple {pb.auc(y, simple):.4f}, "
          f"CatBoost depth 4 {pb.auc(y, cat_ref):.4f}, 5-seed d5 {pb.auc(y, cat5):.4f}, "
          f"net {pb.auc(y, net):.4f}, hist {pb.auc(y, hist):.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    auc_one = pb.auc(y, one_item)
    auc_simple = pb.auc(y, simple)
    auc_ref = pb.auc(y, cat_ref)
    auc_net = pb.auc(y, net)
    refs = {"one": one_item, "simple": simple, "ref": cat_ref, "net": net}

    cands = [
        ("C1  probability average 0.6 x CatBoost (5 seeds) + 0.4 x tuned net",
         0.6 * cat5 + 0.4 * net, "0.6 p(5-seed CatBoost d5 300) + 0.4 p(net 128/600)"),
        ("C2  probability average 0.4 x CatBoost (5 seeds) + 0.6 x tuned net",
         0.4 * cat5 + 0.6 * net, "0.4 p(5-seed CatBoost d5 300) + 0.6 p(net 128/600)"),
        ("C3  log-odds average 0.5 x CatBoost (5 seeds) + 0.5 x tuned net",
         sigmoid(0.5 * logit(cat5) + 0.5 * logit(net)),
         "sigmoid(0.5 logit(5-seed CatBoost d5 300) + 0.5 logit(net 128/600))"),
        ("C4  log-odds average 0.4 x CatBoost (5 seeds) + 0.6 x tuned net",
         sigmoid(0.4 * logit(cat5) + 0.6 * logit(net)),
         "sigmoid(0.4 logit(5-seed CatBoost d5 300) + 0.6 logit(net 128/600))"),
        ("C5  equal probability average, CatBoost (5 seeds) + tuned net + simple logistic",
         (cat5 + net + simple) / 3.0,
         "mean of p(5-seed CatBoost d5 300), p(net 128/600), p(simple logistic)"),
        ("C6  equal probability average, CatBoost (5 seeds) + tuned net + hist GBDT 31 leaves",
         (cat5 + net + hist) / 3.0,
         "mean of p(5-seed CatBoost d5 300), p(net 128/600), p(hist GBDT 31 leaves)"),
    ]

    rows = [
        {"model": NAME_ONE, "kind": "baseline", "auc": auc_one, "note": "simple baseline"},
        {"model": "simple logistic model (ridge 1.0)", "kind": "reference", "auc": auc_simple,
         "note": "Day 2 Part B model"},
        {"model": NAME_REF, "kind": "reference", "auc": auc_ref,
         "note": "best model by the rule (round 2)"},
        {"model": "5-seed CatBoost, depth 5 (300 trees)", "kind": "reference",
         "auc": pb.auc(y, cat5), "note": "round 5 B1"},
        {"model": NET_NAME, "kind": "reference", "auc": auc_net,
         "note": "best point AUC of round 3 (15 settings)"},
        {"model": "hist GBDT, 31 leaves (round 2)", "kind": "reference",
         "auc": pb.auc(y, hist), "note": "round 2 tree model"},
    ]
    for name, pred, note in cands:
        assert np.all(np.isfinite(pred))
        a = pb.auc(y, pred)
        ci_low, ci_high, diff = bootstrap_multi(y, pred, refs, qid)
        one_low, one_high = diff["one"]
        ref_low, ref_high = diff["ref"]
        net_low, net_high = diff["net"]
        passes_simple = (a > auc_simple + 1e-12) and one_low > 0.0
        beats_ref = a > auc_ref + 1e-12
        passes_ref = beats_ref and ref_low > 0.0
        beats_net = a > auc_net + 1e-12
        passes_net = beats_net and net_low > 0.0
        rows.append({
            "model": name, "kind": "model", "auc": a, "ci_low": ci_low,
            "ci_high": ci_high, "auc_minus_one": a - auc_one,
            "one_low": one_low, "one_high": one_high,
            "auc_minus_ref": a - auc_ref, "ref_low": ref_low, "ref_high": ref_high,
            "auc_minus_net": a - auc_net, "net_low": net_low, "net_high": net_high,
            "beats_ref": "yes" if beats_ref else "no",
            "passes_rule_simple": "yes" if passes_simple else "no",
            "passes_rule_ref": "yes" if passes_ref else "no",
            "beats_net": "yes" if beats_net else "no",
            "passes_rule_net": "yes" if passes_net else "no",
            "note": note,
        })
        print(f"  {name[:64]:<64} AUC {a:.4f} [{ci_low:.3f}, {ci_high:.3f}]  "
              f"vs depth 4 {a - auc_ref:+.3f} [{ref_low:+.3f}, {ref_high:+.3f}]  "
              f"vs net {a - auc_net:+.3f} [{net_low:+.3f}, {net_high:+.3f}]"
              + ("  PASSES vs depth 4" if passes_ref else ""), flush=True)

    cols = ["model", "kind", "auc", "ci_low", "ci_high",
            "auc_minus_one", "one_low", "one_high",
            "auc_minus_ref", "ref_low", "ref_high",
            "auc_minus_net", "net_low", "net_high",
            "beats_ref", "passes_rule_simple", "passes_rule_ref",
            "beats_net", "passes_rule_net", "note"]
    csv_path = os.path.join(OUT_DIR, "model_race_blend2.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            if r["kind"] == "model":
                w.writerow([
                    r["model"], r["kind"], f"{r['auc']:.6f}", f"{r['ci_low']:.6f}",
                    f"{r['ci_high']:.6f}", f"{r['auc_minus_one']:+.6f}",
                    f"{r['one_low']:+.6f}", f"{r['one_high']:+.6f}",
                    f"{r['auc_minus_ref']:+.6f}", f"{r['ref_low']:+.6f}",
                    f"{r['ref_high']:+.6f}", f"{r['auc_minus_net']:+.6f}",
                    f"{r['net_low']:+.6f}", f"{r['net_high']:+.6f}",
                    r["beats_ref"], r["passes_rule_simple"], r["passes_rule_ref"],
                    r["beats_net"], r["passes_rule_net"], r["note"]])
            else:
                w.writerow([r["model"], r["kind"], f"{r['auc']:.6f}"] + [""] * 16 + [r["note"]])

    models = [r for r in rows if r["kind"] == "model"]
    pass_ref = [r for r in models if r["passes_rule_ref"] == "yes"]
    pass_net = [r for r in models if r["passes_rule_net"] == "yes"]
    best = max(models, key=lambda r: r["auc"])
    lines = [
        "Day 2 follow-up, round 6 - more blends of CatBoost and the tuned net",
        "Score column: score; 60,343 person-question rows, 8,522 people, 35 studies,",
        "351 questions; same 57 features and 5 folds by question as Part B.",
        f"One earlier answer baseline: {auc_one:.4f}",
        f"Simple logistic model: {auc_simple:.4f}",
        f"CatBoost, depth 4 (best model by the rule): {auc_ref:.4f}",
        f"5-seed CatBoost, depth 5 (300 trees), round 5 B1: {pb.auc(y, cat5):.4f}",
        f"{NET_NAME} (best point AUC of round 3): {auc_net:.4f}",
        f"hist GBDT, 31 leaves (round 2): {pb.auc(y, hist):.4f}",
        "",
        "6 candidates, fixed before the run:",
        "  C1  0.6 x CatBoost (5 seeds) + 0.4 x tuned net      (probabilities)",
        "  C2  0.4 x CatBoost (5 seeds) + 0.6 x tuned net      (probabilities)",
        "  C3  log-odds average 0.5 / 0.5 of the same two",
        "  C4  log-odds average 0.4 CatBoost + 0.6 tuned net",
        "  C5  equal average of CatBoost (5 seeds) + tuned net + simple logistic",
        "  C6  equal average of CatBoost (5 seeds) + tuned net + hist GBDT 31 leaves",
        "",
        "HONEST RULE (same as earlier rounds, fixed before the run):",
        "  vs CatBoost, depth 4 (.644): a candidate replaces it only if its AUC",
        "    is higher and the paired 95% range for AUC(candidate) - AUC(depth 4)",
        "    lies fully above 0.",
        "  vs the tuned net (.647): the same test is reported. A candidate counts",
        "    as the new best only if it also has a higher AUC than the tuned net.",
        "",
        f"{'candidate':<66} {'AUC':>5}  {'95% range':<15} {'vs one':>7}  "
        f"{'vs depth 4 [95% range]':<25} {'vs net [95% range]':<25} rule",
    ]
    for r in models:
        tag = []
        if r["passes_rule_ref"] == "yes":
            tag.append("PASSES vs depth 4")
        if r["passes_rule_net"] == "yes":
            tag.append("PASSES vs net")
        short = r["model"].split()[0] + " " + r["model"].split(None, 1)[1][:57]
        lines.append(
            f"{short:<66} {r['auc']:>5.3f}  [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_minus_one']:>+7.3f}  "
            f"{r['auc_minus_ref']:>+7.3f} [{r['ref_low']:+.3f}, {r['ref_high']:+.3f}]  "
            f"{r['auc_minus_net']:>+7.3f} [{r['net_low']:+.3f}, {r['net_high']:+.3f}]  "
            + ("; ".join(tag) if tag else "no"))
    lines += [
        "",
        f"Candidates that pass the rule vs CatBoost, depth 4: {len(pass_ref)} of {len(models)}",
        f"Candidates that pass the rule vs the tuned net: {len(pass_net)} of {len(models)}",
        f"Highest AUC of the 6 candidates: {best['model']} ({best['auc']:.3f}; "
        f"minus one earlier answer {best['auc_minus_one']:+.3f} "
        f"[{best['one_low']:+.3f}, {best['one_high']:+.3f}]; "
        f"minus depth 4 {best['auc_minus_ref']:+.3f} "
        f"[{best['ref_low']:+.3f}, {best['ref_high']:+.3f}]; "
        f"minus tuned net {best['auc_minus_net']:+.3f} "
        f"[{best['net_low']:+.3f}, {best['net_high']:+.3f}])",
    ]
    if pass_ref and best["auc"] > auc_net + 1e-12:
        lines.append(f"Decision: {best['model']} (AUC {best['auc']:.3f}) replaces "
                     "CatBoost, depth 4 by the rule and has the highest AUC. "
                     "It still needs the score and study-type checks.")
    else:
        lines.append(f"Decision: no candidate replaces CatBoost, depth 4 by the "
                     f"rule. CatBoost, depth 4 (AUC {auc_ref:.3f}) stays the best "
                     "model by the rule. The best point AUC is "
                     f"{best['model']} ({best['auc']:.3f}), not clearly higher "
                     f"than depth 4 ({best['auc_minus_ref']:+.3f} "
                     f"[{best['ref_low']:+.3f}, {best['ref_high']:+.3f}]).")
    lines += [
        "",
        "Notes:",
        "- All candidates use the same 5 folds by question; nothing is fitted on",
        "  the test folds. Weights and forms were fixed before the run.",
        "- Log-odds average: p = sigmoid(w1 * logit(p1) + w2 * logit(p2)), with",
        "  probabilities clipped to 1e-6..1-1e-6.",
        "- The paired ranges use 1,000 bootstrap resamples over questions (the",
        "  same resample for the candidate, the one-item baseline, the simple",
        "  model, CatBoost depth 4 and the tuned net).",
        "- 6 candidates were tried after round 5. That is why the rule was fixed",
        "  before the run.",
    ]
    text = "\n".join(lines) + "\n"
    path = os.path.join(OUT_DIR, "model_race_blend2_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
