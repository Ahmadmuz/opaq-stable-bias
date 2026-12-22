#!/usr/bin/env python3
"""Day 2 follow-up, round 7: a small stacked blend.

A stack learns how much weight to give each base model. The weights must
be learned WITHOUT looking at the 5 test folds. This script does that with
a nested split:

  for each outer fold k (the rows that are held out for testing):
    - inner split: the 4 training folds of k are split again by question.
      For each inner fold j (j != k), every base model is fitted on the
      3 other training folds and predicts fold j. These guesses on the
      training rows are the inputs to the meta model.
    - the meta model (logistic regression on the base models' log-odds,
      ridge 1.0, with an intercept) is fitted on those inner guesses
      only. It never sees fold k.
    - every base model is fitted on all 4 training folds and predicts
      fold k. The meta model turns those guesses into the stack's guess
      for fold k.
  Pool the 5 outer test folds and score the stack once.

Features for each split are rebuilt inside the split: the other-answer
clues for a row use only the rows in that split's training set. No row
from the outer test fold is used to fit a base model or the meta model.

Base models (all fixed in earlier rounds, same 57 features, same score
column and same 5 folds by question as every earlier round):
  - CatBoost, depth 4, 300 trees, lr .05, l2 3 (round 2 best)
  - tuned neural net, 128 units, 600 steps (round 3 best)
  - hist GBDT, 31 leaves, 200 trees (round 2)
Candidates, fixed before the run:
  S1  stack of CatBoost + tuned net (2 base models)
  S2  stack of CatBoost + tuned net + hist GBDT (3 base models)

HONEST RULE (same as the earlier rounds, fixed before the run):
  vs the simple logistic model (.537): a candidate passes only if its AUC
    is higher and the paired 95% range (1,000 bootstrap resamples over
    questions) for AUC(candidate) - AUC(one earlier answer, .519) lies
    fully above 0.
  vs CatBoost, depth 4 (the best model by the rule, .644): a candidate
    replaces it only if its AUC is higher and the paired 95% range for
    AUC(candidate) - AUC(CatBoost, depth 4) lies fully above 0.
  vs the tuned net (.647): the same test is reported. A candidate counts
    as the new best only if it also has a higher AUC than the tuned net.

Run from the project root (needs catboost and scikit-learn):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_stack.py

Uses 4 worker processes (1 thread each). Writes (out/):
    model_race_stack.csv         one row per candidate + references
    model_race_stack_summary.txt the numbers and the learned weights
"""
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import random  # noqa: E402

import numpy as np  # noqa: E402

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

SCORE = "score"
OUT_DIR = "out"
N_WORKERS = 4
N_FOLDS = pb.N_FOLDS
MODEL_KEYS = ("cat", "net", "hist")
NET_KW = dict(hidden=128, iters=600, lr=0.01, l2=1e-3)
META_LAM = 1.0
CANDIDATES = [
    ("S1", ("cat", "net")),
    ("S2", ("cat", "net", "hist")),
]
CAND_NAMES = {
    "S1": "S1  stack of CatBoost depth 4 + tuned net (weights learned on training folds)",
    "S2": "S2  stack of CatBoost depth 4 + tuned net + hist GBDT 31 leaves "
          "(weights learned on training folds)",
}
BASE_NAMES = {
    "cat": "CatBoost, depth 4 (300 trees)",
    "net": "tuned neural net (128 units, 600 steps)",
    "hist": "hist GBDT, 31 leaves (200 trees)",
}

_CACHE = {}


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def load_all():
    """Same rows, labels, features and folds as Part B, plus fold ids."""
    if _CACHE:
        return _CACHE
    cells, y, qid, folds = mr.make_folds()
    rows = pb.load_rows("out/opaq_clean.csv")
    cells2 = pb.build_cells(rows)
    assert len(cells2) == len(cells) == 60_343
    y2, rank = pb.top_third(cells2, SCORE)
    assert np.array_equal(y, y2)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng = random.Random(pb.SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    for fd in folds:
        assert np.array_equal(fd["te"], fold_of == fd["f"])
    Xb = pb.base_matrix(cells)
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)
    one_item = np.zeros(len(y))
    for fd in folds:
        one_item[fd["te"]] = fd["oi_te"]
    _CACHE.update(y=y, qid=qid, folds=folds, fold_of=fold_of, rank=rank,
                  Xb=Xb, by_person=by_person, questions=questions,
                  one_item=one_item, n=len(y))
    return _CACHE


def split_features(d, train_mask, n_cols=57):
    """Build the 57 features for a split from its training rows only.

    A training row leaves out its own question. A held-out row uses all of
    the person's training rows. Rows that are in neither set (the outer
    test fold during an inner split) are filled but never used.
    """
    rank = d["rank"]
    by_person = d["by_person"]
    n = d["n"]
    other_mean = np.zeros(n)
    other_count = np.zeros(n)
    other_missing = np.zeros(n)
    for idx in by_person.values():
        train = [i for i in idx if train_mask[i]]
        total = sum(rank[i] for i in train)
        k = len(train)
        for i in train:
            c = k - 1
            other_count[i] = c
            if c > 0:
                other_mean[i] = (total - rank[i]) / c
            else:
                other_missing[i] = 1.0
        if k > 0:
            for i in idx:
                if not train_mask[i]:
                    other_mean[i] = total / k
        else:
            for i in idx:
                if not train_mask[i]:
                    other_missing[i] = 1.0
        for i in idx:
            if not train_mask[i]:
                other_count[i] = k
    X = np.column_stack([d["Xb"], other_mean, other_count, other_missing])
    assert X.shape[1] == n_cols, X.shape
    return X


def fit_base(key, Xtr, ytr, Xte, seed_fold):
    """Fit one base model on (Xtr, ytr) and return p(test)."""
    if key == "cat":
        m = CatBoostClassifier(
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=1, random_seed=SEED_BASE + seed_fold, **BASE)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    if key == "hist":
        m = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
            random_state=SEED_BASE + seed_fold)
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    if key == "net":
        sXtr, sXte = mr.std_fit(Xtr, Xte)
        fd = {"f": seed_fold, "sXtr": sXtr, "sXte": sXte, "ytr": ytr}
        return mr.neural_net(fd, **NET_KW)
    raise KeyError(key)


def run_split(task):
    """Worker: one nested split (outer fold k, inner fold j or None).

    j is None  -> outer split: test = fold k, train = the other 4 folds.
    j is int   -> inner split: test = fold j, train = folds != k and != j.
    Returns the test-row indices and the 3 base models' guesses on them.
    """
    k, j = task
    t0 = time.time()
    d = load_all()
    fold_of = d["fold_of"]
    y = d["y"]
    if j is None:
        test_f = k
        train_mask = fold_of != k
    else:
        test_f = j
        train_mask = (fold_of != k) & (fold_of != j)
    test_mask = fold_of == test_f
    X = split_features(d, train_mask)
    Xtr, ytr = X[train_mask], y[train_mask]
    rows = np.where(test_mask)[0]
    Xte = X[rows]
    preds = {}
    for key in MODEL_KEYS:
        p = fit_base(key, Xtr, ytr, Xte, test_f)
        assert np.all(np.isfinite(p)), key
        preds[key] = p.astype(np.float64)
    return {"k": k, "j": j, "rows": rows, "preds": preds,
            "seconds": time.time() - t0}


def meta_fit(Z, y, lam=META_LAM):
    """Logistic meta model on standardised log-odds. Returns (mu, sd, w)."""
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    keep = sd > 1e-12
    Zs = np.zeros_like(Z)
    Zs[:, keep] = (Z[:, keep] - mu[keep]) / sd[keep]
    w = pb.fit_logistic(Zs, y, lam=lam)
    return mu, sd, keep, w


def meta_apply(Z, mu, sd, keep, w):
    Zs = np.zeros_like(Z)
    Zs[:, keep] = (Z[:, keep] - mu[keep]) / sd[keep]
    return pb.predict(Zs, w)


def raw_weights(mu, sd, keep, w):
    """Convert standardised meta weights back to raw-log-odds weights."""
    beta = np.zeros_like(w[1:])
    beta[keep] = w[1:][keep] / sd[keep]
    b0 = w[0] - float(np.sum(beta * mu))
    return b0, beta


def main():
    t0 = time.time()
    d = load_all()
    cells, y, qid, folds = mr.make_folds()
    n = len(y)
    fold_of = d["fold_of"]
    one_item = d["one_item"]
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

    # Tiny option check first: a bad CatBoost option must not throw away a run.
    Xsmall = d["Xb"][:300]
    CatBoostClassifier(loss_function="Logloss", verbose=False,
                       allow_writing_files=False, thread_count=1,
                       iterations=2, **{k: v for k, v in BASE.items()
                                        if k != "iterations"}).fit(
        Xsmall, y[:300])
    print("  option check OK", flush=True)

    tasks = [(k, None) for k in range(N_FOLDS)]
    tasks += [(k, j) for k in range(N_FOLDS) for j in range(N_FOLDS) if j != k]
    assert len(tasks) == 25
    results = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS,
                             mp_context=get_context("spawn")) as ex:
        for res in ex.map(run_split, tasks):
            results[(res["k"], res["j"])] = res
            tag = f"outer {res['k']} test {res['j'] if res['j'] is not None else res['k']}"
            print(f"  done {tag:<16} ({res['seconds']:.0f}s)", flush=True)
    print(f"  all {len(results)} nested splits fitted ({time.time() - t0:.0f}s)",
          flush=True)

    # Pool the outer test-fold guesses of each base model.
    outer = {key: np.full(n, np.nan) for key in MODEL_KEYS}
    for k in range(N_FOLDS):
        res = results[(k, None)]
        assert len(res["rows"]) == int((fold_of == k).sum())
        for key in MODEL_KEYS:
            outer[key][res["rows"]] = res["preds"][key]
    for key in MODEL_KEYS:
        assert np.all(np.isfinite(outer[key])), key

    # Inner guesses for the training rows of each outer fold.
    inner = {k: {key: np.full(n, np.nan) for key in MODEL_KEYS}
             for k in range(N_FOLDS)}
    for k in range(N_FOLDS):
        for j in range(N_FOLDS):
            if j == k:
                continue
            res = results[(k, j)]
            for key in MODEL_KEYS:
                inner[k][key][res["rows"]] = res["preds"][key]
        for key in MODEL_KEYS:
            rows = fold_of != k
            assert np.all(np.isfinite(inner[k][key][rows])), (k, key)

    # The outer fits must reproduce the earlier single-model results exactly.
    auc_one = pb.auc(y, one_item)
    auc_simple = pb.auc(y, simple)
    auc_base = {key: pb.auc(y, outer[key]) for key in MODEL_KEYS}
    assert abs(auc_base["cat"] - gbdt["CatBoost, depth 4"]) < 5e-5, auc_base
    assert abs(auc_base["net"] - net_file) < 5e-5, auc_base
    assert abs(auc_base["hist"] - gbdt["hist GBDT, 31 leaves"]) < 5e-5, auc_base
    print(f"  references: one {auc_one:.4f}, simple {auc_simple:.4f}, "
          f"CatBoost d4 {auc_base['cat']:.4f}, net {auc_base['net']:.4f}, "
          f"hist {auc_base['hist']:.4f}", flush=True)

    # ---- stacks: weights learned on each outer fold's training rows only ---
    stack_preds = {}
    weight_log = []
    for tag, subset in CANDIDATES:
        pred = np.full(n, np.nan)
        for k in range(N_FOLDS):
            rows_tr = np.where(fold_of != k)[0]
            rows_te = np.where(fold_of == k)[0]
            Z_tr = np.column_stack([logit(inner[k][key][rows_tr]) for key in subset])
            mu, sd, keep, w = meta_fit(Z_tr, y[rows_tr])
            Z_te = np.column_stack([logit(outer[key][rows_te]) for key in subset])
            pred[rows_te] = meta_apply(Z_te, mu, sd, keep, w)
            b0, beta = raw_weights(mu, sd, keep, w)
            weight_log.append({
                "cand": tag, "k": k, "subset": subset, "b0": b0,
                "beta": beta, "mu": mu, "sd": sd, "w": w,
            })
            print(f"  {tag} outer {k}: raw weights "
                  + ", ".join(f"{key} {b:+.3f}" for key, b in zip(subset, beta))
                  + f", intercept {b0:+.3f}", flush=True)
        assert np.all(np.isfinite(pred)), tag
        stack_preds[tag] = pred

    auc_net = auc_base["net"]
    auc_ref = auc_base["cat"]
    refs = {"one": one_item, "simple": simple, "ref": outer["cat"],
            "net": outer["net"]}

    rows_out = [
        {"model": NAME_ONE, "kind": "baseline", "auc": auc_one, "note": "simple baseline"},
        {"model": "simple logistic model (ridge 1.0)", "kind": "reference",
         "auc": auc_simple, "note": "Day 2 Part B model"},
        {"model": NAME_REF, "kind": "reference", "auc": auc_ref,
         "note": "best model by the rule (round 2)"},
        {"model": BASE_NAMES["net"] + " (round 3)", "kind": "reference",
         "auc": auc_net, "note": "best point AUC of round 3"},
        {"model": "hist GBDT, 31 leaves (round 2)", "kind": "reference",
         "auc": auc_base["hist"], "note": "round 2 tree model"},
    ]
    for tag, subset in CANDIDATES:
        pred = stack_preds[tag]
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
        rows_out.append({
            "model": CAND_NAMES[tag], "kind": "model", "auc": a,
            "ci_low": ci_low, "ci_high": ci_high,
            "auc_minus_one": a - auc_one, "one_low": one_low, "one_high": one_high,
            "auc_minus_ref": a - auc_ref, "ref_low": ref_low, "ref_high": ref_high,
            "auc_minus_net": a - auc_net, "net_low": net_low, "net_high": net_high,
            "beats_ref": "yes" if beats_ref else "no",
            "passes_rule_simple": "yes" if passes_simple else "no",
            "passes_rule_ref": "yes" if passes_ref else "no",
            "beats_net": "yes" if beats_net else "no",
            "passes_rule_net": "yes" if passes_net else "no",
            "note": "meta: logistic on log-odds, ridge 1.0; "
                    f"base: {', '.join(subset)}; weights fitted on inner splits "
                    "of the training folds only",
        })
        print(f"  {tag}  AUC {a:.4f} [{ci_low:.3f}, {ci_high:.3f}]  "
              f"vs depth 4 {a - auc_ref:+.3f} [{ref_low:+.3f}, {ref_high:+.3f}]  "
              f"vs net {a - auc_net:+.3f} [{net_low:+.3f}, {net_high:+.3f}]"
              + ("  PASSES vs depth 4" if passes_ref else "")
              + ("  PASSES vs net" if passes_net else ""), flush=True)

    cols = ["model", "kind", "auc", "ci_low", "ci_high",
            "auc_minus_one", "one_low", "one_high",
            "auc_minus_ref", "ref_low", "ref_high",
            "auc_minus_net", "net_low", "net_high",
            "beats_ref", "passes_rule_simple", "passes_rule_ref",
            "beats_net", "passes_rule_net", "note"]
    csv_path = os.path.join(OUT_DIR, "model_race_stack.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows_out:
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
                w.writerow([r["model"], r["kind"], f"{r['auc']:.6f}"] + [""] * 16
                           + [r["note"]])

    models = [r for r in rows_out if r["kind"] == "model"]
    pass_ref = [r for r in models if r["passes_rule_ref"] == "yes"]
    pass_net = [r for r in models if r["passes_rule_net"] == "yes"]
    best = max(models, key=lambda r: r["auc"])
    lines = [
        "Day 2 follow-up, round 7 - small stacked blend, weights learned on",
        "the training folds only (nested split by question)",
        "Score column: score; 60,343 person-question rows, 8,522 people, 35 studies,",
        "351 questions; same 57 features and 5 folds by question as Part B.",
        f"One earlier answer baseline: {auc_one:.4f}",
        f"Simple logistic model: {auc_simple:.4f}",
        f"CatBoost, depth 4 (best model by the rule): {auc_ref:.4f}",
        f"Tuned neural net (128 units, 600 steps, round 3): {auc_net:.4f}",
        f"Hist GBDT, 31 leaves (round 2): {auc_base['hist']:.4f}",
        "",
        "2 candidates, fixed before the run:",
        "  S1  stack of CatBoost depth 4 + tuned net",
        "  S2  stack of CatBoost depth 4 + tuned net + hist GBDT 31 leaves",
        "Meta model: logistic regression on the base models' log-odds,",
        "ridge 1.0, with an intercept.",
        "",
        "NESTED SPLIT (why the weights are honest):",
        "  For each outer fold k, the base-model guesses on the 4 training",
        "  folds come from inner splits by question (fit on 3 folds, guess",
        "  the 4th). The meta weights are fitted on those guesses only, then",
        "  applied to the base-model guesses for fold k. Features are rebuilt",
        "  inside every split, so no row of fold k is used to fit a base",
        "  model, the features or the meta weights.",
        "",
        "Learned raw-log-odds weights (p = sigmoid(b0 + sum beta_i * logit(p_i))):",
    ]
    for tag, subset in CANDIDATES:
        lines.append(f"  {tag}:")
        betas = {key: [] for key in subset}
        b0s = []
        for wl in weight_log:
            if wl["cand"] != tag:
                continue
            b0s.append(wl["b0"])
            for key, b in zip(subset, wl["beta"]):
                betas[key].append(b)
        lines.append("    fold  " + "  ".join(f"{key:>8}" for key in subset)
                     + "  intercept")
        idx = 0
        for wl in weight_log:
            if wl["cand"] != tag:
                continue
            lines.append(f"    {wl['k']:>4}  "
                         + "  ".join(f"{b:>+8.3f}" for b in wl["beta"])
                         + f"  {wl['b0']:>+9.3f}")
            idx += 1
        lines.append("    mean  " + "  ".join(
            f"{float(np.mean(betas[key])):>+8.3f}" for key in subset)
            + f"  {float(np.mean(b0s)):>+9.3f}")
    lines += [
        "",
        "HONEST RULE (same as earlier rounds, fixed before the run):",
        "  vs the simple logistic model (.537): a candidate passes only if its",
        "    AUC is higher and the paired 95% range for AUC(candidate) -",
        "    AUC(one earlier answer, .519) lies fully above 0.",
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
        f"Highest AUC of the 2 candidates: {best['model']} ({best['auc']:.3f}; "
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
        lines.append("Decision: no stacked candidate replaces CatBoost, depth 4 by "
                     f"the rule. CatBoost, depth 4 (AUC {auc_ref:.3f}) stays the "
                     "best model by the rule. The best point AUC is "
                     f"{best['model']} ({best['auc']:.3f}), not clearly higher "
                     f"than depth 4 ({best['auc_minus_ref']:+.3f} "
                     f"[{best['ref_low']:+.3f}, {best['ref_high']:+.3f}]).")
    lines += [
        "",
        "Notes:",
        "- All candidates use the same 5 folds by question. The blend weights",
        "  are fitted on inner splits of the training folds only, so the outer",
        "  test folds play no part in fitting the weights.",
        "- The base models and their settings were chosen in earlier rounds",
        "  using these same 5 folds. That earlier choice is not undone by this",
        "  nested split: this check removes the blend-weight fitting only.",
        "- The paired ranges use 1,000 bootstrap resamples over questions (the",
        "  same resample for the candidate, the one-item baseline, the simple",
        "  model, CatBoost depth 4 and the tuned net).",
        "- 2 candidates were tried. That is why the rule was fixed before the",
        "  run, and why any pass would still need checks on other scores and",
        "  study types.",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_stack_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
