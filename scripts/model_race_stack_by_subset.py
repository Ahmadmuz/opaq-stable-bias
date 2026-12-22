#!/usr/bin/env python3
"""Day 2 follow-up, round 8: score and study-type checks for the stacked blend
S1 and the C3 log-odds blend, against CatBoost depth 4 and the tuned net.

Round 7 chose the stacked blend S1 (CatBoost, depth 4 + tuned neural net,
128 units, 600 steps; meta weights learned on the training folds only)
as the best model by the rule: AUC .650 [.610, .687], +.006 [+.000, +.015]
vs CatBoost, depth 4 (.644). The pass was on a knife edge (lower end +.0001),
and S1 had not been checked on the 4 scores and 3 study types (16 groups).
This script runs that check, and it runs the best point blend C3 (.653661,
log-odds average 0.5 x 5-seed CatBoost depth 5 + 0.5 x tuned net) in the
same 16 groups so the two can be compared.

Same rows, labels, features, 5-fold-by-question split (re-shuffled inside
each group, exactly as partb_model.run_subset, model_race_gbdt_by_subset.py
and model_race_nn_tune_by_subset.py) and paired bootstrap over questions
as the earlier rounds. The score column changes the label (top third of
pull by that score), as in every earlier score check.

Models in each group:
  CatBoost, depth 4 (300 trees, lr .05, l2 3): the round 2 best model.
  tuned neural net (1 hidden layer, 128 units, 600 steps; lr .01, l2 1e-3).
  S1: stack of CatBoost depth 4 + tuned net. The meta model (logistic on
      the base models' log-odds, ridge 1.0, with an intercept) is fitted
      with a nested split inside the group: for each outer fold k, the
      base-model guesses on the 4 training folds come from inner splits
      by question (fit on 3 folds, guess the 4th), and the meta weights
      are fitted on those inner guesses only. Features are rebuilt inside
      every split from that split's training rows only.
  C3: sigmoid(0.5 * logit(5-seed CatBoost depth 5) + 0.5 * logit(tuned
      net)); seed s uses seed SEED_BASE + 1000*s + fold, as in
      model_race_blend2.py. C3 has fixed 0.5/0.5 weights, so it has no
      learned weights to fit.

HONEST RULE (same as the earlier rounds, fixed before the run):
  vs the simple logistic model: a model holds in a group only if its AUC
    is higher than the simple logistic model's AUC for that group and the
    paired 95% range (1,000 bootstrap resamples over questions) for
    AUC(model) - AUC(one earlier answer) lies fully above 0.
  vs another model (CatBoost depth 4, the tuned net, or the other blend):
    a model beats the other in a group only if its AUC is higher and the
    paired 95% range for the gap lies fully above 0. If the range lies
    fully below 0, the other model is clearly better. Otherwise the two
    are not clearly different.

Run from the project root (needs catboost and scikit-learn):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_stack_by_subset.py

Uses 4 worker processes (1 thread each; set STACK_SUBSET_WORKERS to change
this). Each finished group is saved to a temporary checkpoint, so a stopped
run starts again from the last finished group. Writes (out/):
    model_race_stack_by_subset.csv         one row per group (16 rows)
    model_race_stack_by_subset_summary.txt the numbers to quote
"""
import csv
import json
import multiprocessing
import os
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402
import model_race as mr  # noqa: E402
from model_race_cat_tune import (  # noqa: E402
    BASE, SEED_BASE, bootstrap_multi)
from model_race_stack import (  # noqa: E402
    NET_KW, fit_base, logit, meta_apply, meta_fit, raw_weights,
    split_features as _stack_split_features)

try:
    from catboost import CatBoostClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"This script needs catboost and scikit-learn ({exc})")

OUT_DIR = "out"
N_WORKERS = int(os.environ.get("STACK_SUBSET_WORKERS", "4"))
# One line of JSON per finished group, so a stopped run can pick up where it
# stopped (the file is removed when both output files are written).
CKPT = os.path.join(tempfile.gettempdir(),
                    "model_race_stack_by_subset_partial.jsonl")
N_FOLDS = pb.N_FOLDS
N_SEEDS = 5
SUBSET_ORDER = ("all", "online", "lab", "class")
CAT5 = dict(BASE, depth=5)          # 5-seed CatBoost, depth 5 (300 trees)
KEYS = ("cat", "net")

_ROWS = None
_STATE = {}


def split_features(d, train_mask):
    """The features for one split, built from its training rows only.

    Same code as model_race_stack.split_features. The column count is
    Xb + 3 (a study-type group can have fewer dummy columns than 57).
    """
    return _stack_split_features(d, train_mask,
                                 n_cols=d["Xb"].shape[1] + 3)


def get_subset(subset, type_code, score, lean=False):
    """Build (and cache) one group: rows, labels, folds, features, fold ids.

    lean=True (workers) skips the outer-fold feature matrices, the one-item
    baseline and the qid list; they are not needed for fitting one split.
    """
    global _ROWS
    key = (subset, score, bool(lean))
    if _STATE.get("key") == key:
        return _STATE
    if _ROWS is None:
        _ROWS = pb.load_rows("out/opaq_clean.csv")
    cells = pb.build_cells(_ROWS)
    _ROWS = None            # do not keep the raw rows: workers are many
    if type_code is not None:
        cells = [c for c in cells if c["type"] == type_code]
    n = len(cells)
    y, rank = pb.top_third(cells, score)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng = random.Random(pb.SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    Xb = pb.base_matrix(cells)
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)
    d = {"rank": rank, "by_person": by_person, "n": n, "Xb": Xb}
    state = {"key": key, "subset": subset, "score": score, "n": n, "y": y,
             "fold_of": fold_of, "questions": questions, "d": d}
    if not lean:
        qid = np.array([q[0] + "\x1f" + q[1] for q in questions])
        outer_X = {}
        one_item = np.full(n, 0.5)
        for f in range(N_FOLDS):
            om, oc, omiss, oi = pb.other_features(rank, by_person, questions,
                                                  fold_of, f)
            outer_X[f] = np.column_stack([Xb, om, oc, omiss])
            one_item[fold_of == f] = oi[fold_of == f]
            # The stack's split builder must give the same outer-fold features.
            assert np.allclose(split_features(d, fold_of != f), outer_X[f])
        state.update(qid=qid, outer_X=outer_X, one_item=one_item)
    _STATE.clear()
    _STATE.update(state)
    return _STATE


def run_s1_split(args):
    """Worker: one nested split of S1 (outer fold k, inner fold j or None).

    j is None  -> outer split: test = fold k, train = the other 4 folds.
    j is int   -> inner split: test = fold j, train = folds != k and != j.
    """
    subset, type_code, score, k, j = args
    t0 = time.time()
    s = get_subset(subset, type_code, score, lean=True)
    fold_of, y = s["fold_of"], s["y"]
    if j is None:
        test_f = k
        train_mask = fold_of != k
    else:
        test_f = j
        train_mask = (fold_of != k) & (fold_of != j)
    X = split_features(s["d"], train_mask)
    rows = np.where(fold_of == test_f)[0]
    Xtr, ytr, Xte = X[train_mask], y[train_mask], X[rows]
    preds = {}
    for key in KEYS:
        p = fit_base(key, Xtr, ytr, Xte, test_f)
        assert np.all(np.isfinite(p)), key
        preds[key] = p.astype(np.float64)
    return {"k": k, "j": j, "rows": rows, "preds": preds,
            "seconds": time.time() - t0}


def run_c3_fit(args):
    """Worker: one seed of CatBoost depth 5 on an outer split (for C3)."""
    subset, type_code, score, f, seed_i = args
    t0 = time.time()
    s = get_subset(subset, type_code, score, lean=True)
    fold_of, y = s["fold_of"], s["y"]
    train_mask = fold_of != f
    X = split_features(s["d"], train_mask)
    rows = np.where(fold_of == f)[0]
    m = CatBoostClassifier(
        loss_function="Logloss", verbose=False, allow_writing_files=False,
        thread_count=1, random_seed=SEED_BASE + 1000 * seed_i + f, **CAT5)
    m.fit(X[train_mask], y[train_mask])
    p = m.predict_proba(X[rows])[:, 1]
    return {"f": f, "seed": seed_i, "rows": rows,
            "pred": p.astype(np.float64), "seconds": time.time() - t0}


def run_group(job, ex):
    """Run one group: nested S1 splits, C3 fits, then all comparisons."""
    subset, type_code, score = job
    t0 = time.time()
    s = get_subset(subset, type_code, score)
    n, y, fold_of, qid = s["n"], s["y"], s["fold_of"], s["qid"]
    assert len(set(s["questions"])) >= N_FOLDS
    assert y.sum() > 0 and y.sum() < n

    # ---- 25 nested splits for S1 (outer 5 + inner 20) ---------------------
    s1_args = [(subset, type_code, score, k, None) for k in range(N_FOLDS)]
    s1_args += [(subset, type_code, score, k, j)
                for k in range(N_FOLDS) for j in range(N_FOLDS) if j != k]
    assert len(s1_args) == 25
    results = {}
    futs = [ex.submit(run_s1_split, a) for a in s1_args]
    for fut in as_completed(futs):
        res = fut.result()
        results[(res["k"], res["j"])] = res
        jj = "out" if res["j"] is None else f"in{res['j']}"
        print(f"    {subset:<7} {score:<13} S1 split k={res['k']} {jj} "
              f"done ({res['seconds']:.0f}s)", flush=True)
    print(f"  {subset:<7} {score:<13} 25 S1 splits fitted "
          f"({time.time() - t0:.0f}s)", flush=True)

    outer = {key: np.full(n, np.nan) for key in KEYS}
    for k in range(N_FOLDS):
        res = results[(k, None)]
        assert len(res["rows"]) == int((fold_of == k).sum())
        for key in KEYS:
            outer[key][res["rows"]] = res["preds"][key]
    for key in KEYS:
        assert np.all(np.isfinite(outer[key])), key
    inner = {k: {key: np.full(n, np.nan) for key in KEYS}
             for k in range(N_FOLDS)}
    for k in range(N_FOLDS):
        for j in range(N_FOLDS):
            if j == k:
                continue
            res = results[(k, j)]
            for key in KEYS:
                inner[k][key][res["rows"]] = res["preds"][key]
        for key in KEYS:
            rows = fold_of != k
            assert np.all(np.isfinite(inner[k][key][rows])), (k, key)

    # ---- S1: meta weights learned on each outer fold's training rows only -
    s1 = np.full(n, np.nan)
    w_cat, w_net = [], []
    for k in range(N_FOLDS):
        rows_tr = np.where(fold_of != k)[0]
        rows_te = np.where(fold_of == k)[0]
        Z_tr = np.column_stack([logit(inner[k][key][rows_tr]) for key in KEYS])
        mu, sd, keep, w = meta_fit(Z_tr, y[rows_tr])
        Z_te = np.column_stack([logit(outer[key][rows_te]) for key in KEYS])
        s1[rows_te] = meta_apply(Z_te, mu, sd, keep, w)
        _, beta = raw_weights(mu, sd, keep, w)
        w_cat.append(float(beta[0]))
        w_net.append(float(beta[1]))
    assert np.all(np.isfinite(s1))
    w_cat_mean = float(np.mean(w_cat))
    w_net_mean = float(np.mean(w_net))

    # ---- C3: 5 seeds of CatBoost depth 5, averaged with the tuned net -----
    t1 = time.time()
    c3_args = [(subset, type_code, score, f, si)
               for f in range(N_FOLDS) for si in range(N_SEEDS)]
    seed_preds = {si: np.full(n, np.nan) for si in range(N_SEEDS)}
    for res in ex.map(run_c3_fit, c3_args):
        seed_preds[res["seed"]][res["rows"]] = res["pred"]
    for si in range(N_SEEDS):
        assert np.all(np.isfinite(seed_preds[si])), si
    cat5 = np.mean([seed_preds[si] for si in range(N_SEEDS)], axis=0)
    c3 = mr.sigmoid(0.5 * logit(cat5) + 0.5 * logit(outer["net"]))
    print(f"  {subset:<7} {score:<13} C3 (25 CatBoost fits) "
          f"({time.time() - t1:.0f}s)", flush=True)

    # ---- simple logistic model (same steps as partb_model.run_subset) -----
    simple = np.zeros(n)
    for f in range(N_FOLDS):
        te = fold_of == f
        X = s["outer_X"][f]
        fd = {"f": f, "te": te, "ytr": y[~te]}
        fd["sXtr"], fd["sXte"] = mr.std_fit(X[~te], X[te])
        simple[te] = mr.logistic_full(fd, 1.0)

    one_item = s["one_item"]
    cat, net = outer["cat"], outer["net"]
    aucs = {"s1": pb.auc(y, s1), "cat": pb.auc(y, cat), "net": pb.auc(y, net),
            "c3": pb.auc(y, c3), "simple": pb.auc(y, simple),
            "one": pb.auc(y, one_item)}
    print(f"  {subset:<7} {score:<13} AUC  S1 {aucs['s1']:.4f}  C3 "
          f"{aucs['c3']:.4f}  CatBoost {aucs['cat']:.4f}  net "
          f"{aucs['net']:.4f}  simple {aucs['simple']:.4f}  "
          f"({time.time() - t0:.0f}s total)", flush=True)

    # ---- paired bootstraps (same question resamples) ----------------------
    s1_lo, s1_hi, d1 = bootstrap_multi(
        y, s1, {"one": one_item, "cat": cat, "net": net, "c3": c3}, qid)
    c3_lo, c3_hi, d3 = bootstrap_multi(
        y, c3, {"one": one_item, "cat": cat, "net": net, "s1": s1}, qid)
    s1_one_lo, s1_one_hi = d1["one"]
    s1_cat_lo, s1_cat_hi = d1["cat"]
    s1_net_lo, s1_net_hi = d1["net"]
    s1_c3_lo, s1_c3_hi = d1["c3"]
    c3_one_lo, c3_one_hi = d3["one"]
    c3_cat_lo, c3_cat_hi = d3["cat"]
    c3_net_lo, c3_net_hi = d3["net"]

    r = {
        "subset": subset, "score": score, "rows": n,
        "questions": len(set(s["questions"])),
        "s1_auc": aucs["s1"], "s1_ci_low": s1_lo, "s1_ci_high": s1_hi,
        "cat_auc": aucs["cat"], "net_auc": aucs["net"],
        "c3_auc": aucs["c3"], "c3_ci_low": c3_lo, "c3_ci_high": c3_hi,
        "logistic_auc": aucs["simple"], "one_auc": aucs["one"],
        "s1_minus_one": aucs["s1"] - aucs["one"],
        "s1_one_low": s1_one_lo, "s1_one_high": s1_one_hi,
        "s1_minus_cat": aucs["s1"] - aucs["cat"],
        "s1_cat_low": s1_cat_lo, "s1_cat_high": s1_cat_hi,
        "s1_minus_net": aucs["s1"] - aucs["net"],
        "s1_net_low": s1_net_lo, "s1_net_high": s1_net_hi,
        "s1_minus_c3": aucs["s1"] - aucs["c3"],
        "s1_c3_low": s1_c3_lo, "s1_c3_high": s1_c3_hi,
        "c3_minus_one": aucs["c3"] - aucs["one"],
        "c3_one_low": c3_one_lo, "c3_one_high": c3_one_hi,
        "c3_minus_cat": aucs["c3"] - aucs["cat"],
        "c3_cat_low": c3_cat_lo, "c3_cat_high": c3_cat_hi,
        "c3_minus_net": aucs["c3"] - aucs["net"],
        "c3_net_low": c3_net_lo, "c3_net_high": c3_net_hi,
        "s1_w_cat_mean": w_cat_mean, "s1_w_net_mean": w_net_mean,
        "s1_w_cat_folds": " ".join(f"{b:+.3f}" for b in w_cat),
        "s1_w_net_folds": " ".join(f"{b:+.3f}" for b in w_net),
        "fold_aucs_s1": " ".join(
            f"{pb.auc(y[fold_of == f], s1[fold_of == f]):.6f}"
            for f in range(N_FOLDS)),
        "fold_aucs_c3": " ".join(
            f"{pb.auc(y[fold_of == f], c3[fold_of == f]):.6f}"
            for f in range(N_FOLDS)),
        "seconds": time.time() - t0,
    }
    # Rule flags: beats = higher AUC; passes = beats and the range is fully
    # above 0; clearly worse = the range for (candidate - other) is below 0.
    r["s1_passes_simple"] = bool(aucs["s1"] > aucs["simple"]
                                 and s1_one_lo > 0.0)
    r["s1_passes_cat"] = bool(aucs["s1"] > aucs["cat"] and s1_cat_lo > 0.0)
    r["cat_beats_s1"] = bool(s1_cat_hi < 0.0)
    r["s1_passes_net"] = bool(aucs["s1"] > aucs["net"] and s1_net_lo > 0.0)
    r["net_beats_s1"] = bool(s1_net_hi < 0.0)
    r["s1_passes_c3"] = bool(aucs["s1"] > aucs["c3"] and s1_c3_lo > 0.0)
    r["c3_beats_s1"] = bool(s1_c3_hi < 0.0)
    r["c3_passes_simple"] = bool(aucs["c3"] > aucs["simple"]
                                 and c3_one_lo > 0.0)
    r["c3_passes_cat"] = bool(aucs["c3"] > aucs["cat"] and c3_cat_lo > 0.0)
    r["cat_beats_c3"] = bool(c3_cat_hi < 0.0)
    r["c3_passes_net"] = bool(aucs["c3"] > aucs["net"] and c3_net_lo > 0.0)
    r["net_beats_c3"] = bool(c3_net_hi < 0.0)
    return r


def main():
    t0 = time.time()
    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="",
              encoding="utf-8") as f:
        logistic_ref = {(r["subset"], r["score"]): float(r["auc"])
                        for r in csv.DictReader(f)}
    with open(os.path.join(OUT_DIR, "model_race_gbdt_by_subset.csv"),
              newline="", encoding="utf-8") as f:
        gbdt_ref = {(r["subset"], r["score"]): r for r in csv.DictReader(f)}
    with open(os.path.join(OUT_DIR, "model_race_nn_tune_by_subset.csv"),
              newline="", encoding="utf-8") as f:
        net_ref = {(r["subset"], r["score"]): r for r in csv.DictReader(f)}
    with open(os.path.join(OUT_DIR, "model_race_stack.csv"), newline="",
              encoding="utf-8") as f:
        stack_all = next(float(r["auc"]) for r in csv.DictReader(f)
                         if r["kind"] == "model" and r["model"].startswith("S1"))
    with open(os.path.join(OUT_DIR, "model_race_blend2.csv"), newline="",
              encoding="utf-8") as f:
        c3_all = next(float(r["auc"]) for r in csv.DictReader(f)
                      if r["kind"] == "model" and r["model"].startswith("C3"))

    # Tiny option check: a bad CatBoost option must not throw away the run.
    rng_chk = np.random.default_rng(0)
    CatBoostClassifier(loss_function="Logloss", verbose=False,
                       allow_writing_files=False, thread_count=1,
                       random_seed=1, **CAT5).fit(
        rng_chk.normal(size=(60, 3)), np.array([0, 1] * 30))
    print("  option check OK", flush=True)

    jobs = [("all", None, sc) for sc in pb.SCORES]
    for t in ("1", "2", "3"):
        for sc in pb.SCORES:
            jobs.append((pb.TYPE_LABEL[t], t, sc))
    assert len(jobs) == 16

    done = {}
    if os.path.exists(CKPT):
        with open(CKPT, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rr = json.loads(line)
                except json.JSONDecodeError:
                    continue        # a cut-off line from a stopped run
                if not {"subset", "score", "s1_auc"} <= set(rr):
                    continue
                done[(rr["subset"], rr["score"])] = rr

    results = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
        for job in jobs:
            key = (job[0], job[2])
            if key in done:
                print(f"  {job[0]} x {job[2]}: already done (checkpoint)",
                      flush=True)
                results.append(done[key])
                continue
            r = run_group(job, ex)
            results.append(r)
            with open(CKPT, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")

    results.sort(key=lambda r: (SUBSET_ORDER.index(r["subset"]),
                                pb.SCORES.index(r["score"])))
    assert len(results) == 16

    # ---- check every reference number against the earlier files -----------
    worst = 0.0
    for r in results:
        k = (r["subset"], r["score"])
        checks = [
            ("cat", r["cat_auc"], float(gbdt_ref[k]["auc"])),
            ("net", r["net_auc"], float(net_ref[k]["auc"])),
            ("simple", r["logistic_auc"], logistic_ref[k]),
            ("one", r["one_auc"], float(gbdt_ref[k]["auc_one_item"])),
        ]
        for name, got, ref in checks:
            worst = max(worst, abs(got - ref))
            assert abs(got - ref) < 5e-5, (k, name, got, ref)
    k = ("all", "score")
    r_all = next(r for r in results if (r["subset"], r["score"]) == k)
    assert abs(r_all["s1_auc"] - stack_all) < 5e-5, (r_all["s1_auc"], stack_all)
    assert abs(r_all["c3_auc"] - c3_all) < 5e-5, (r_all["c3_auc"], c3_all)
    print(f"  references reproduced (max diff {worst:.2e}); all x score: "
          f"S1 {r_all['s1_auc']:.6f} vs {stack_all:.6f}, "
          f"C3 {r_all['c3_auc']:.6f} vs {c3_all:.6f}", flush=True)

    # ---- out/model_race_stack_by_subset.csv --------------------------------
    cols = ["subset", "score", "rows", "questions",
            "s1_auc", "s1_ci_low", "s1_ci_high",
            "cat_auc", "net_auc", "c3_auc", "c3_ci_low", "c3_ci_high",
            "logistic_auc", "one_auc",
            "s1_minus_one", "s1_one_low", "s1_one_high",
            "s1_minus_cat", "s1_cat_low", "s1_cat_high",
            "s1_minus_net", "s1_net_low", "s1_net_high",
            "s1_minus_c3", "s1_c3_low", "s1_c3_high",
            "s1_passes_simple", "s1_passes_cat", "cat_beats_s1",
            "s1_passes_net", "net_beats_s1", "s1_passes_c3", "c3_beats_s1",
            "c3_minus_one", "c3_one_low", "c3_one_high",
            "c3_minus_cat", "c3_cat_low", "c3_cat_high",
            "c3_minus_net", "c3_net_low", "c3_net_high",
            "c3_passes_simple", "c3_passes_cat", "cat_beats_c3",
            "c3_passes_net", "net_beats_c3",
            "s1_w_cat_mean", "s1_w_net_mean",
            "s1_w_cat_folds", "s1_w_net_folds",
            "fold_aucs_s1", "fold_aucs_c3"]
    sign_cols = {"s1_minus_one", "s1_one_low", "s1_one_high",
                 "s1_minus_cat", "s1_cat_low", "s1_cat_high",
                 "s1_minus_net", "s1_net_low", "s1_net_high",
                 "s1_minus_c3", "s1_c3_low", "s1_c3_high",
                 "c3_minus_one", "c3_one_low", "c3_one_high",
                 "c3_minus_cat", "c3_cat_low", "c3_cat_high",
                 "c3_minus_net", "c3_net_low", "c3_net_high",
                 "s1_w_cat_mean", "s1_w_net_mean"}
    float6 = {"s1_auc", "s1_ci_low", "s1_ci_high", "cat_auc", "net_auc",
              "c3_auc", "c3_ci_low", "c3_ci_high", "logistic_auc", "one_auc"}

    def fmt(col, v):
        if isinstance(v, bool):
            return "yes" if v else "no"
        if col in sign_cols:
            return f"{v:+.6f}"
        if col in float6:
            return f"{v:.6f}"
        return v

    csv_path = os.path.join(OUT_DIR, "model_race_stack_by_subset.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            w.writerow([fmt(c, r[c]) for c in cols])

    # ---- out/model_race_stack_by_subset_summary.txt -----------------------
    n_g = len(results)
    s1_pass_simple = [r for r in results if r["s1_passes_simple"]]
    c3_pass_simple = [r for r in results if r["c3_passes_simple"]]
    s1_beat_cat = [r for r in results if r["s1_passes_cat"]]
    cat_beat_s1 = [r for r in results if r["cat_beats_s1"]]
    s1_beat_net = [r for r in results if r["s1_passes_net"]]
    net_beat_s1 = [r for r in results if r["net_beats_s1"]]
    s1_beat_c3 = [r for r in results if r["s1_passes_c3"]]
    c3_beat_s1 = [r for r in results if r["c3_beats_s1"]]
    c3_beat_cat = [r for r in results if r["c3_passes_cat"]]
    cat_beat_c3 = [r for r in results if r["cat_beats_c3"]]
    c3_beat_net = [r for r in results if r["c3_passes_net"]]
    net_beat_c3 = [r for r in results if r["net_beats_c3"]]

    def lbl(rows):
        return ", ".join(f"{r['subset']} x {r['score']}" for r in rows) or "none"

    def gap(r, which, model="s1"):
        if model == "s1":
            return (f"{r['s1_minus_' + which]:+.3f} "
                    f"[{r['s1_' + which + '_low']:+.3f}, "
                    f"{r['s1_' + which + '_high']:+.3f}]")
        return (f"{r['c3_minus_' + which]:+.3f} "
                f"[{r['c3_' + which + '_low']:+.3f}, "
                f"{r['c3_' + which + '_high']:+.3f}]")

    lines = [
        "Day 2 follow-up, round 8 - the stacked blend S1 and the C3 blend on",
        "the 4 scores and 3 study types (16 groups)",
        "Same 60,343 person-question rows (split by study type where needed),",
        "up to 57 features (question facts, study details and the person's",
        "other answers; a group with fewer levels has fewer dummy columns),",
        "5 folds by question re-shuffled inside each group, paired bootstrap",
        "over questions (1,000 resamples) - same steps as the earlier checks.",
        "",
        "Models in each group:",
        "  CatBoost, depth 4, 300 trees, lr .05, l2 3 (round 2 best)",
        "  tuned neural net, 128 units, 600 steps (round 3 best)",
        "  S1: stack of CatBoost depth 4 + tuned net; the meta weights",
        "      (logistic on log-odds, ridge 1.0, intercept) are fitted inside",
        "      each group with nested splits by question, on the training",
        "      folds only; features rebuilt inside every split",
        "  C3: sigmoid(0.5 logit(5-seed CatBoost depth 5) + 0.5 logit(tuned",
        "      net)); fixed 0.5/0.5 weights; each seed trained on the same",
        "      4 training folds as the other models",
        "",
        "HONEST RULE (same as earlier rounds, fixed before the run):",
        "  vs the simple logistic model: a model holds in a group only if its",
        "    AUC is higher than the simple model's AUC for that group and the",
        "    paired 95% range for AUC(model) - AUC(one earlier answer) lies",
        "    fully above 0.",
        "  vs another model: a model beats the other in a group only if its",
        "    AUC is higher and the paired 95% range for the gap lies fully",
        "    above 0; if the range lies fully below 0, the other is clearly",
        "    better; otherwise they are not clearly different.",
        "",
        "S1 IN EACH GROUP (against the simple model, CatBoost, the net, C3):",
        f"{'subset':<7} {'score':<13} {'S1 AUC':>6} {'95% range':<15} "
        f"{'vs one [95% range]':<26} {'vs CatBoost d4 [95% range]':<32} "
        f"{'vs net [95% range]':<28} {'vs C3 [95% range]':<28} rule",
    ]
    for r in results:
        tag = []
        tag.append("vs simple" if r["s1_passes_simple"] else "FAILS simple")
        if r["s1_passes_cat"]:
            tag.append("BEATS CATBOOST")
        elif r["cat_beats_s1"]:
            tag.append("CatBoost better")
        else:
            tag.append("n.s. vs CatBoost")
        if r["s1_passes_net"]:
            tag.append("beats net")
        elif r["net_beats_s1"]:
            tag.append("net better")
        else:
            tag.append("n.s. vs net")
        if r["s1_passes_c3"]:
            tag.append("beats C3")
        elif r["c3_beats_s1"]:
            tag.append("C3 better")
        else:
            tag.append("n.s. vs C3")
        lines.append(
            f"{r['subset']:<7} {r['score']:<13} {r['s1_auc']:>6.3f} "
            f"[{r['s1_ci_low']:.3f}, {r['s1_ci_high']:.3f}]  "
            f"{gap(r, 'one'):<26} {gap(r, 'cat'):<32} {gap(r, 'net'):<28} "
            f"{gap(r, 'c3'):<28} " + "; ".join(tag))

    lines += [
        "",
        "C3 IN EACH GROUP (for comparison, same rule):",
        f"{'subset':<7} {'score':<13} {'C3 AUC':>6} {'95% range':<15} "
        f"{'vs one [95% range]':<26} {'vs CatBoost d4 [95% range]':<32} "
        f"{'vs net [95% range]':<28} rule",
    ]
    for r in results:
        tag = []
        tag.append("vs simple" if r["c3_passes_simple"] else "FAILS simple")
        if r["c3_passes_cat"]:
            tag.append("BEATS CATBOOST")
        elif r["cat_beats_c3"]:
            tag.append("CatBoost better")
        else:
            tag.append("n.s. vs CatBoost")
        if r["c3_passes_net"]:
            tag.append("beats net")
        elif r["net_beats_c3"]:
            tag.append("net better")
        else:
            tag.append("n.s. vs net")
        lines.append(
            f"{r['subset']:<7} {r['score']:<13} {r['c3_auc']:>6.3f} "
            f"[{r['c3_ci_low']:.3f}, {r['c3_ci_high']:.3f}]  "
            f"{gap(r, 'one', 'c3'):<26} {gap(r, 'cat', 'c3'):<32} "
            f"{gap(r, 'net', 'c3'):<28} " + "; ".join(tag))

    lines += [
        "",
        "COUNTS (out of 16 groups)",
        f"  S1 passes the rule vs the simple model: {len(s1_pass_simple)} of {n_g}"
        + (f"  (fails: {lbl([r for r in results if not r['s1_passes_simple']])})"
           if len(s1_pass_simple) < n_g else ""),
        f"  C3 passes the rule vs the simple model: {len(c3_pass_simple)} of {n_g}"
        + (f"  (fails: {lbl([r for r in results if not r['c3_passes_simple']])})"
           if len(c3_pass_simple) < n_g else ""),
        "",
        f"  S1 vs CatBoost, depth 4: S1 beats it by the rule in {len(s1_beat_cat)}"
        f" of {n_g}; CatBoost is clearly better in {len(cat_beat_s1)}; "
        f"not clearly different in {n_g - len(s1_beat_cat) - len(cat_beat_s1)}",
        f"    S1 beats CatBoost in: {lbl(s1_beat_cat)}",
        f"    CatBoost clearly better in: {lbl(cat_beat_s1)}",
        f"  C3 vs CatBoost, depth 4: C3 beats it by the rule in {len(c3_beat_cat)}"
        f" of {n_g}; CatBoost is clearly better in {len(cat_beat_c3)}; "
        f"not clearly different in {n_g - len(c3_beat_cat) - len(cat_beat_c3)}",
        f"    C3 beats CatBoost in: {lbl(c3_beat_cat)}",
        f"    CatBoost clearly better in: {lbl(cat_beat_c3)}",
        "",
        f"  S1 vs tuned net: S1 beats it in {len(s1_beat_net)} of {n_g}; "
        f"the net is clearly better in {len(net_beat_s1)}; "
        f"not clearly different in {n_g - len(s1_beat_net) - len(net_beat_s1)}",
        f"    S1 beats the net in: {lbl(s1_beat_net)}",
        f"    Net clearly better in: {lbl(net_beat_s1)}",
        f"  C3 vs tuned net: C3 beats it in {len(c3_beat_net)} of {n_g}; "
        f"the net is clearly better in {len(net_beat_c3)}; "
        f"not clearly different in {n_g - len(c3_beat_net) - len(net_beat_c3)}",
        f"    C3 beats the net in: {lbl(c3_beat_net)}",
        f"    Net clearly better in: {lbl(net_beat_c3)}",
        "",
        f"  S1 vs C3: S1 beats C3 by the rule in {len(s1_beat_c3)} of {n_g}; "
        f"C3 beats S1 in {len(c3_beat_s1)}; "
        f"not clearly different in {n_g - len(s1_beat_c3) - len(c3_beat_s1)}",
        f"    S1 beats C3 in: {lbl(s1_beat_c3)}",
        f"    C3 beats S1 in: {lbl(c3_beat_s1)}",
        "",
        "LEARNED S1 WEIGHTS (raw log-odds weights, mean over the 5 folds)",
        f"  {'subset':<7} {'score':<13} {'CatBoost':>9} {'tuned net':>10}  "
        "CatBoost weights by fold",
    ]
    for r in results:
        lines.append(
            f"  {r['subset']:<7} {r['score']:<13} {r['s1_w_cat_mean']:>+9.3f} "
            f"{r['s1_w_net_mean']:>+10.3f}  {r['s1_w_cat_folds']}")
    lines += [
        "",
        "Reference checks:",
        f"  CatBoost depth 4, tuned net, simple logistic model and the one-item",
        f"  baseline match out/model_race_gbdt_by_subset.csv,",
        f"  out/model_race_nn_tune_by_subset.csv and out/partb_results.csv in all",
        f"  16 groups (largest difference {worst:.1e}). All x score reproduces",
        f"  S1 from out/model_race_stack.csv ({stack_all:.6f}) and C3 from",
        f"  out/model_race_blend2.csv ({c3_all:.6f}).",
        "",
        "Notes:",
        "- Each group uses its own 5-fold split by question (same seed and",
        "  same steps as the earlier group checks). The paired range resamples",
        "  whole questions inside the group (1,000 times), with the same",
        "  resamples for every model.",
        "- Class is small (596 rows, 6 questions, 2 studies): its ranges",
        "  cover question variation only and are wide. Treat class as tentative.",
        "- C3 uses fixed 0.5/0.5 log-odds weights, so no weight fitting is",
        "  needed in a group. S1's weights are fitted on inner splits of each",
        "  group's training folds only. Both blends use base models and",
        "  settings chosen in earlier rounds on these same rows.",
        "- The all x score S1 pass vs CatBoost depth 4 (round 7) had a lower",
        "  range end of +.0001. The other 15 groups are new checks of S1.",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_stack_by_subset_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    if os.path.exists(CKPT):
        os.remove(CKPT)
    print(f"wrote {csv_path} and {summ_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
