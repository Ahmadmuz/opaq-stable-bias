#!/usr/bin/env python3
"""Day 2 follow-up, round 3: score and study-type checks for the best tuned net.

The neural-net tuning (scripts/model_race_nn_tune.py) chose the net with
128 hidden units and 600 training steps (AUC .647, score column, all data).
This script runs that same tuned net and CatBoost, depth 4 (the previous
best, AUC .644), on the 4 scores and the 3 study types that have rows:
16 groups. Same 60,343 rows, 57 features, 5-fold-by-question split and
paired bootstrap over questions as partb_model.py, model_race_by_subset.py,
model_race_gbdt_by_subset.py and model_race_nn_tune.py.

HONEST RULES (same as the earlier rounds, fixed before the runs):
  vs the simple logistic model: the tuned net holds in a group only if its
    AUC is higher than the simple logistic model's AUC for that group and
    the paired 95% range for AUC(net) - AUC(one earlier answer) lies fully
    above 0.
  vs CatBoost, depth 4: the tuned net is better than CatBoost in a group
    only if its AUC is higher and the paired 95% range for
    AUC(net) - AUC(CatBoost) lies fully above 0.

Run from the project root (needs catboost):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_nn_tune_by_subset.py

Writes (out/):
    model_race_nn_tune_by_subset.csv         one row per group (16 rows)
    model_race_nn_tune_by_subset_summary.txt the numbers to quote
"""
import csv
import multiprocessing
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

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
HIDDEN = 128
STEPS = 600
LR = 0.01
L2 = 1e-3
N_WORKERS = 4
SUBSET_ORDER = ("all", "online", "lab", "class")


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


def run_subset(cells, score, subset):
    """Same fold split as partb_model.run_subset, with the tuned net and
    CatBoost, depth 4 (same seed and settings as model_race_gbdt.py)."""
    n = len(cells)
    y, rank = pb.top_third(cells, score)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng = random.Random(pb.SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % pb.N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    qid = np.array([q[0] + "\x1f" + q[1] for q in questions])
    Xb = pb.base_matrix(cells)
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)

    pred_net = np.zeros(n)
    pred_cat = np.zeros(n)
    one_item = np.full(n, 0.5)
    fold_aucs = []
    for f in range(pb.N_FOLDS):
        te = fold_of == f
        tr = ~te
        om, oc, omiss, oi = pb.other_features(rank, by_person, questions, fold_of, f)
        X = np.column_stack([Xb, om, oc, omiss])
        Xtr, Xte = X[tr], X[te]
        sXtr, sXte = mr.std_fit(Xtr, Xte)
        fd = {"f": f, "ytr": y[tr], "sXtr": sXtr, "sXte": sXte}
        pred_net[te] = mr.neural_net(fd, hidden=HIDDEN, iters=STEPS, lr=LR, l2=L2)
        m = CatBoostClassifier(
            iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3.0,
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=2, random_seed=SEED_BASE + f)
        m.fit(Xtr, y[tr])
        pred_cat[te] = m.predict_proba(Xte)[:, 1]
        one_item[te] = oi[te]
        fold_aucs.append(pb.auc(y[te], pred_net[te]))

    assert np.all(np.isfinite(pred_net)) and np.all(np.isfinite(pred_cat))
    auc_all = pb.auc(y, pred_net)
    auc_cat = pb.auc(y, pred_cat)
    auc_one = pb.auc(y, one_item)
    ci_low, ci_high, d = bootstrap_multi(
        y, pred_net, {"one": one_item, "cat": pred_cat}, qid)
    one_low, one_high = d["one"]
    cat_low, cat_high = d["cat"]
    return {
        "subset": subset, "score": score, "rows": n, "questions": len(qs),
        "auc": auc_all, "ci_low": ci_low, "ci_high": ci_high,
        "auc_one_item": auc_one, "auc_minus_one_item": auc_all - auc_one,
        "diff_low": one_low, "diff_high": one_high,
        "cat_auc": auc_cat, "auc_minus_cat": auc_all - auc_cat,
        "vs_cat_low": cat_low, "vs_cat_high": cat_high,
        "fold_aucs": fold_aucs,
    }


def run_job(job):
    subset, score, type_code = job
    t0 = time.time()
    rows = pb.load_rows("out/opaq_clean.csv")
    cells = pb.build_cells(rows)
    if type_code is not None:
        cells = [c for c in cells if c["type"] == type_code]
    r = run_subset(cells, score, subset)
    r["seconds"] = time.time() - t0
    return r


def main():
    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="",
              encoding="utf-8") as f:
        logistic = {(r["subset"], r["score"]): float(r["auc"])
                    for r in csv.DictReader(f)}
    with open(os.path.join(OUT_DIR, "model_race_gbdt_by_subset.csv"), newline="",
              encoding="utf-8") as f:
        cat_ref = {(r["subset"], r["score"]): float(r["auc"])
                   for r in csv.DictReader(f)}
    with open(os.path.join(OUT_DIR, "model_race_nn_tune.csv"), newline="",
              encoding="utf-8") as f:
        nn_ref_all = next(float(r["auc"]) for r in csv.DictReader(f)
                          if r["hidden"] == str(HIDDEN) and r["iters"] == str(STEPS))

    jobs = [("all", sc, None) for sc in pb.SCORES]
    for t in ("1", "2", "3"):
        for sc in pb.SCORES:
            jobs.append((pb.TYPE_LABEL[t], sc, t))

    results = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
        futs = {ex.submit(run_job, job): job for job in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"  done {r['subset']:<7} {r['score']:<13} "
                  f"AUC {r['auc']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
                  f"CatBoost {r['cat_auc']:.3f}  vs CatBoost {r['auc_minus_cat']:+.3f} "
                  f"[{r['vs_cat_low']:+.3f}, {r['vs_cat_high']:+.3f}]  "
                  f"({r['seconds']:.0f}s)", flush=True)

    results.sort(key=lambda r: (SUBSET_ORDER.index(r["subset"]),
                                pb.SCORES.index(r["score"])))
    assert len(results) == 16

    bad = 0.0
    for r in results:
        k = (r["subset"], r["score"])
        bad = max(bad, abs(r["cat_auc"] - cat_ref[k]))
        assert abs(r["cat_auc"] - cat_ref[k]) < 5e-5, (k, r["cat_auc"], cat_ref[k])
    assert abs(next(r["auc"] for r in results
                    if r["subset"] == "all" and r["score"] == "score")
               - nn_ref_all) < 5e-5
    print(f"  references reproduced: CatBoost matches model_race_gbdt_by_subset.csv "
          f"(max diff {bad:.2e}); tuned net all x score {nn_ref_all:.4f}")

    for r in results:
        k = (r["subset"], r["score"])
        r["logistic_auc"] = logistic[k]
        r["beats_logistic"] = r["auc"] > r["logistic_auc"]
        r["passes_rule"] = bool(r["beats_logistic"] and r["diff_low"] > 0.0)
        r["beats_catboost"] = r["auc"] > r["cat_auc"]
        r["passes_rule_vs_catboost"] = bool(r["beats_catboost"] and r["vs_cat_low"] > 0.0)
        r["cat_clearly_better"] = bool(r["vs_cat_high"] < 0.0)

    # ---- out/model_race_nn_tune_by_subset.csv --------------------------
    cols = ["subset", "score", "rows", "questions", "auc", "ci_low", "ci_high",
            "auc_one_item", "auc_minus_one_item", "diff_low", "diff_high",
            "logistic_auc", "beats_logistic", "passes_rule",
            "cat_auc", "auc_minus_cat", "vs_cat_low", "vs_cat_high",
            "beats_catboost", "passes_rule_vs_catboost", "cat_clearly_better",
            "fold_aucs"]
    csv_path = os.path.join(OUT_DIR, "model_race_nn_tune_by_subset.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            w.writerow([
                r["subset"], r["score"], r["rows"], r["questions"],
                f"{r['auc']:.6f}", f"{r['ci_low']:.6f}", f"{r['ci_high']:.6f}",
                f"{r['auc_one_item']:.6f}", f"{r['auc_minus_one_item']:+.6f}",
                f"{r['diff_low']:+.6f}", f"{r['diff_high']:+.6f}",
                f"{r['logistic_auc']:.6f}",
                "yes" if r["beats_logistic"] else "no",
                "yes" if r["passes_rule"] else "no",
                f"{r['cat_auc']:.6f}", f"{r['auc_minus_cat']:+.6f}",
                f"{r['vs_cat_low']:+.6f}", f"{r['vs_cat_high']:+.6f}",
                "yes" if r["beats_catboost"] else "no",
                "yes" if r["passes_rule_vs_catboost"] else "no",
                "yes" if r["cat_clearly_better"] else "no",
                " ".join(f"{a:.6f}" for a in r["fold_aucs"]),
            ])

    # ---- out/model_race_nn_tune_by_subset_summary.txt -------------------
    passed = [r for r in results if r["passes_rule"]]
    failed = [r for r in results if not r["passes_rule"]]
    beats_cat = [r for r in results if r["passes_rule_vs_catboost"]]
    cat_beats = [r for r in results if r["cat_clearly_better"]]
    unclear = [r for r in results
               if not r["passes_rule_vs_catboost"] and not r["cat_clearly_better"]]
    lines = [
        "Day 2 follow-up, round 3 - the best tuned neural net (128 units, 600 steps):",
        "score and study-type checks, every group against CatBoost, depth 4",
        "Same 60,343 rows, 57 features and 5 folds by question as Day 2-3.",
        "Net: 1 hidden layer, 128 units, 600 steps, lr .01, weight decay 1e-3",
        "(best of the 15 settings in model_race_nn_tune.py).",
        "CatBoost: depth 4, 300 trees, lr .05, l2 3 (best model of round 2).",
        "Rule 1 (vs simple logistic model): the tuned net holds in a group only",
        "if its AUC is higher than the simple logistic model's AUC there and the",
        "paired 95% range for AUC(net) - AUC(one earlier answer) lies fully above 0.",
        "Rule 2 (vs CatBoost, depth 4): the tuned net is better than CatBoost in",
        "a group only if its AUC is higher and the paired 95% range for",
        "AUC(net) - AUC(CatBoost) lies fully above 0.",
        "",
        f"{'subset':<7} {'score':<13} {'net AUC':>8}  {'95% range':<15} "
        f"{'one-item':>8} {'minus one [95% range]':<26} {'logistic':>8} "
        f"{'CatBoost':>8} {'vs CatBoost [95% range]':<25} rule",
    ]
    for r in results:
        tag = "PASSES" if r["passes_rule"] else "no"
        if r["passes_rule_vs_catboost"]:
            tag += " | BEATS CATBOOST"
        elif r["cat_clearly_better"]:
            tag += " | CatBoost better"
        else:
            tag += " | n.s. vs CatBoost"
        lines.append(
            f"{r['subset']:<7} {r['score']:<13} {r['auc']:>8.3f}  "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_one_item']:>8.3f} "
            f"{r['auc_minus_one_item']:>+7.3f} [{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]  "
            f"{r['logistic_auc']:>8.3f} {r['cat_auc']:>8.3f} "
            f"{r['auc_minus_cat']:>+7.3f} [{r['vs_cat_low']:+.3f}, {r['vs_cat_high']:+.3f}]  {tag}")
    lines += [
        "",
        f"Groups where the tuned net passes rule 1 (vs simple model): {len(passed)} of {len(results)}",
    ]
    if passed:
        lines.append("  " + "; ".join(f"{r['subset']} x {r['score']} ({r['auc']:.3f})"
                                       for r in passed))
    if failed:
        lines.append("Groups where it does not pass rule 1: "
                     + "; ".join(f"{r['subset']} x {r['score']}" for r in failed))
    lines.append("")
    lines.append(f"Groups where the tuned net beats CatBoost by rule 2: {len(beats_cat)} of {len(results)}")
    if beats_cat:
        lines.append("  " + "; ".join(
            f"{r['subset']} x {r['score']} ({r['auc']:.3f} vs {r['cat_auc']:.3f}, "
            f"gap {r['auc_minus_cat']:+.3f} [{r['vs_cat_low']:+.3f}, {r['vs_cat_high']:+.3f}])"
            for r in beats_cat))
    lines.append(f"Groups where CatBoost beats the tuned net by rule 2 (range below 0): {len(cat_beats)} of {len(results)}")
    if cat_beats:
        lines.append("  " + "; ".join(
            f"{r['subset']} x {r['score']} ({r['auc']:.3f} vs {r['cat_auc']:.3f}, "
            f"gap {r['auc_minus_cat']:+.3f} [{r['vs_cat_low']:+.3f}, {r['vs_cat_high']:+.3f}])"
            for r in cat_beats))
    lines.append(f"Groups where the two are not clearly different (range includes 0): {len(unclear)} of {len(results)}")
    if unclear:
        lines.append("  " + "; ".join(
            f"{r['subset']} x {r['score']} ({r['auc']:.3f} vs {r['cat_auc']:.3f}, "
            f"gap {r['auc_minus_cat']:+.3f} [{r['vs_cat_low']:+.3f}, {r['vs_cat_high']:+.3f}])"
            for r in unclear))
    lines += [
        "",
        "Decision:",
    ]
    if not beats_cat and not cat_beats:
        lines.append("  No group is a clear win for either model by the rule. On all data")
        lines.append("  (score column): tuned net .647 vs CatBoost .644, gap +.003")
        lines.append("  [-.012, +.020]. Both stay close; CatBoost stays the best model")
        lines.append("  of round 2 on the score column by the rule (no setting beat it).")
    else:
        if beats_cat:
            lines.append("  Tuned net beats CatBoost by the rule in "
                         + ", ".join(f"{r['subset']} x {r['score']}" for r in beats_cat) + ".")
        if cat_beats:
            lines.append("  CatBoost beats the tuned net by the rule in "
                         + ", ".join(f"{r['subset']} x {r['score']}" for r in cat_beats) + ".")
        if unclear:
            lines.append("  Not clearly different: "
                         + ", ".join(f"{r['subset']} x {r['score']}" for r in unclear) + ".")
        lines.append("  Overall on all data (score column): tuned net .647 vs CatBoost .644,")
        lines.append("  gap +.003 [-.012, +.020] (not clearly different).")
    lines += [
        "",
        "Notes:",
        "- 'beats logistic' compares with the simple logistic model (ridge 1.0)",
        "  from Day 2, Part B, same rows and folds. The CatBoost column matches",
        "  out/model_race_gbdt_by_subset.csv exactly (checked); the tuned net on",
        "  all data x score matches out/model_race_nn_tune.csv (.647).",
        "Field and mixed have no rows. Class is small (596 rows, 6 questions).",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_nn_tune_by_subset_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}")


if __name__ == "__main__":
    main()
