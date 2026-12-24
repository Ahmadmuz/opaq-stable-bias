#!/usr/bin/env python3
"""Out-of-fold predictions for the reference models (local check, Task 3).

Recomputes, on the same rows, features and folds as Round 8, the out-of-fold
predictions of the reference models used in the local Kumo comparison:
  one earlier answer, simple logistic (ridge 1.0), CatBoost depth 4,
  tuned neural net (128 units, 600 steps), hist GBDT 31 leaves,
  5-seed CatBoost depth 5 (seed average), C3 and S1.
Checks each pooled AUC (and the S1/C3 fold AUCs) against the saved Round
6/7/8 values, then writes:
  out/local_refs_oof.csv           one row per person-question row, all models
  out/local_refs_oof_summary.txt   AUCs, fold AUCs and the reference checks

Run from the project root (needs catboost and scikit-learn; 4 worker processes):
    PYTHONPATH=/tmp/pylib_boost python3 scripts/local_refs_oof.py
"""
import csv
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402
import model_race as mr  # noqa: E402
import model_race_stack as ms  # noqa: E402

OUT_CSV = "out/local_refs_oof.csv"
OUT_TXT = "out/local_refs_oof_summary.txt"
CACHE = "out/local_refs_oof_cache.pkl"
N_FOLDS = 5
N_SEEDS = 5
N_WORKERS = int(os.environ.get("REFS_OOF_WORKERS", "5"))
SEED_BASE = pb.SEED % (2 ** 31 - 1)
BEST5 = dict(iterations=300, depth=5, learning_rate=0.05, l2_leaf_reg=3.0)
NET_KW = dict(hidden=128, iters=600, lr=0.01, l2=1e-3)
TOL = 5e-5


def cat5_task(s):
    """One seed of the 5-seed CatBoost depth 5 out-of-fold predictions."""
    from catboost import CatBoostClassifier
    d = ms.load_all()
    fold_of, y, n = d["fold_of"], d["y"], d["n"]
    pred = np.zeros(n)
    for k in range(N_FOLDS):
        tr = fold_of != k
        te = fold_of == k
        X = ms.split_features(d, tr)
        m = CatBoostClassifier(
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=2, random_seed=SEED_BASE + 1000 * s + k, **BEST5)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return "cat5", s, pred


def net_task(k):
    """Tuned neural net on outer fold k (same fit as Round 7 fit_base)."""
    d = ms.load_all()
    fold_of, y = d["fold_of"], d["y"]
    tr = fold_of != k
    te = fold_of == k
    X = ms.split_features(d, tr)
    sXtr, sXte = mr.std_fit(X[tr], X[te])
    fd = {"f": k, "sXtr": sXtr, "sXte": sXte, "ytr": y[tr]}
    return "net", k, np.where(te)[0], mr.neural_net(fd, **NET_KW)


def saved_refs():
    """Read the saved reference AUCs from the Round 2-8 files."""
    def col(path, name, colname, starts=None):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["model"] == name:
                    return float(r[colname])
        raise KeyError((path, name))
    out = {}
    out["cat4"] = col("out/model_race_gbdt.csv", "CatBoost, depth 4", "auc")
    out["hist"] = col("out/model_race_gbdt.csv", "hist GBDT, 31 leaves", "auc")
    out["net"] = col("out/model_race_nn_tune.csv",
                     "neural net, 128 units, 600 steps", "auc")
    with open("out/model_race_stack.csv", newline="", encoding="utf-8") as f:
        out["s1"] = next(float(r["auc"]) for r in csv.DictReader(f)
                         if r["kind"] == "model" and r["model"].startswith("S1"))
    with open("out/model_race_blend2.csv", newline="", encoding="utf-8") as f:
        out["c3"] = next(float(r["auc"]) for r in csv.DictReader(f)
                         if r["kind"] == "model" and r["model"].startswith("C3"))
    with open("out/model_race_stack_by_subset.csv", newline="", encoding="utf-8") as f:
        r8 = next(r for r in csv.DictReader(f)
                  if r["subset"] == "all" and r["score"] == "score")
    out["simple"] = float(r8["logistic_auc"])
    out["one_item"] = float(r8["one_auc"])
    out["fold_s1"] = [float(v) for v in r8["fold_aucs_s1"].split()]
    out["fold_c3"] = [float(v) for v in r8["fold_aucs_c3"].split()]
    return out


def main():
    t0 = time.time()
    saved = saved_refs()
    d = ms.load_all()
    cells, y, qid, folds = mr.make_folds()
    n = len(y)
    fold_of = d["fold_of"]
    one_item = d["one_item"]
    simple = np.zeros(n)
    for fd in folds:
        simple[fd["te"]] = mr.logistic_full(fd, 1.0)
    print(f"[{time.time() - t0:.0f}s] data ready; simple logistic done", flush=True)

    # S1: 25 nested splits (same worker as Round 7).
    tasks = [(k, None) for k in range(N_FOLDS)]
    tasks += [(k, j) for k in range(N_FOLDS) for j in range(N_FOLDS) if j != k]
    assert len(tasks) == 25
    results = {}
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            cache = pickle.load(f)
        print(f"[{time.time() - t0:.0f}s] cache has {len(cache)} entries", flush=True)
    todo = []
    for k, j in tasks:
        if f"s1_{k}_{j}" in cache:
            results[(k, j)] = cache[f"s1_{k}_{j}"]
        else:
            todo.append((k, j))
    if results:
        print(f"  {len(results)} of 25 S1 splits from cache; {len(todo)} to do",
              flush=True)

    def save_cache():
        with open(CACHE + ".tmp", "wb") as f:
            pickle.dump(cache, f)
        os.replace(CACHE + ".tmp", CACHE)

    if todo:
        with ProcessPoolExecutor(max_workers=N_WORKERS,
                                 mp_context=get_context("spawn")) as ex:
            for res in ex.map(ms.run_split, todo):
                results[(res["k"], res["j"])] = res
                cache[f"s1_{res['k']}_{res['j']}"] = res
                save_cache()
                tag = f"outer {res['k']} test {res['j'] if res['j'] is not None else res['k']}"
                print(f"  done {tag:<16} ({res['seconds']:.0f}s) [{time.time() - t0:.0f}s]",
                      flush=True)
    outer = {key: np.full(n, np.nan) for key in ms.MODEL_KEYS}
    for k in range(N_FOLDS):
        res = results[(k, None)]
        for key in ms.MODEL_KEYS:
            outer[key][res["rows"]] = res["preds"][key]
    inner = {k: {key: np.full(n, np.nan) for key in ms.MODEL_KEYS}
             for k in range(N_FOLDS)}
    for k in range(N_FOLDS):
        for j in range(N_FOLDS):
            if j == k:
                continue
            res = results[(k, j)]
            for key in ms.MODEL_KEYS:
                inner[k][key][res["rows"]] = res["preds"][key]
    s1 = np.full(n, np.nan)
    for k in range(N_FOLDS):
        rows_tr = np.where(fold_of != k)[0]
        rows_te = np.where(fold_of == k)[0]
        Z_tr = np.column_stack([ms.logit(inner[k][key][rows_tr])
                                for key in ("cat", "net")])
        mu, sd, keep, w = ms.meta_fit(Z_tr, y[rows_tr])
        Z_te = np.column_stack([ms.logit(outer[key][rows_te])
                                for key in ("cat", "net")])
        s1[rows_te] = ms.meta_apply(Z_te, mu, sd, keep, w)
        print(f"  S1 outer {k} weights "
              + ", ".join(f"{key} {b:+.3f}" for key, b in
                          zip(("cat", "net"), ms.raw_weights(mu, sd, keep, w)[1])),
              flush=True)
    assert np.all(np.isfinite(s1))

    # C3 pieces: 5 seeds of CatBoost depth 5 and the tuned net.
    cat5_seeds = {}
    net_c3 = np.full(n, np.nan)
    cj = []
    for s in range(N_SEEDS):
        if f"cat5_{s}" in cache:
            cat5_seeds[s] = cache[f"cat5_{s}"]
            print(f"  cat5 seed {s} from cache (AUC {pb.auc(y, cat5_seeds[s]):.4f})",
                  flush=True)
        else:
            cj.append(("cat5", s))
    for k in range(N_FOLDS):
        if f"net_{k}" in cache:
            rows_k, pred_k = cache[f"net_{k}"]
            net_c3[rows_k] = pred_k
            print(f"  net fold {k} from cache (AUC {pb.auc(y[rows_k], pred_k):.4f})",
                  flush=True)
        else:
            cj.append(("net", k))
    if cj:
        with ProcessPoolExecutor(max_workers=N_WORKERS,
                                 mp_context=get_context("spawn")) as ex:
            futs = [ex.submit(cat5_task, idx) if kind == "cat5"
                    else ex.submit(net_task, idx) for kind, idx in cj]
            for fut in futs:
                r = fut.result()
                if r[0] == "cat5":
                    _, s, pred = r
                    cat5_seeds[s] = pred
                    cache[f"cat5_{s}"] = pred
                    print(f"  cat5 seed {s} done (AUC {pb.auc(y, pred):.4f}) "
                          f"[{time.time() - t0:.0f}s]", flush=True)
                else:
                    _, k, rows, pred = r
                    net_c3[rows] = pred
                    cache[f"net_{k}"] = (rows, pred)
                    print(f"  net fold {k} done (AUC {pb.auc(y[rows], pred):.4f}) "
                          f"[{time.time() - t0:.0f}s]", flush=True)
                save_cache()
    cat5 = np.mean([cat5_seeds[s] for s in range(N_SEEDS)], axis=0)
    c3 = mr.sigmoid(0.5 * ms.logit(cat5) + 0.5 * ms.logit(net_c3))

    cols = [
        ("one_item", one_item), ("simple", simple), ("cat4", outer["cat"]),
        ("net", outer["net"]), ("hist", outer["hist"]), ("cat5", cat5),
        ("s1", s1), ("c3", c3),
    ]
    lines = [
        "Out-of-fold predictions for the reference models (local recompute)",
        "Same 60,343 rows, 57 features (rebuilt inside each fold), score column",
        "and 5 folds by question (seed 20261220) as Round 8.",
        "",
        f"{'model':<10} {'pooled AUC':>10} {'saved':>9} {'diff':>9}   fold AUCs (folds 0-4)",
    ]
    checks_ok = True
    pooled_saved = {"one_item": saved["one_item"], "simple": saved["simple"],
                    "cat4": saved["cat4"], "net": saved["net"],
                    "hist": saved["hist"], "s1": saved["s1"], "c3": saved["c3"]}
    for name, pred in cols:
        assert np.all(np.isfinite(pred)), name
        a = pb.auc(y, pred)
        fa = [pb.auc(y[fold_of == k], pred[fold_of == k]) for k in range(N_FOLDS)]
        sv = pooled_saved.get(name)
        diff = (a - sv) if sv is not None else float("nan")
        noted = ""
        if sv is not None and abs(diff) > TOL:
            checks_ok = False
            noted = "  <-- DIFFERS"
        lines.append(f"{name:<10} {a:>10.6f} {('%.6f' % sv) if sv is not None else 'n/a':>9} "
                     f"{('%+.1e' % diff) if sv is not None else 'n/a':>9}   "
                     + " ".join(f"{v:.4f}" for v in fa) + noted)
        if name == "s1":
            fd = max(abs(x - z) for x, z in zip(fa, saved["fold_s1"]))
            lines.append(f"    S1 fold AUCs vs Round 8 saved list: max diff {fd:.1e}"
                         + ("" if fd < TOL else "  <-- DIFFERS"))
            checks_ok = checks_ok and fd < TOL
        if name == "c3":
            fd = max(abs(x - z) for x, z in zip(fa, saved["fold_c3"]))
            lines.append(f"    C3 fold AUCs vs Round 8 saved list: max diff {fd:.1e}"
                         + ("" if fd < TOL else "  <-- DIFFERS"))
            checks_ok = checks_ok and fd < TOL
    nd = float(np.max(np.abs(outer["net"] - net_c3)))
    lines += [
        "",
        f"Tuned net, Round 7 outer fits vs make_folds fits: max abs diff {nd:.2e}",
        f"Reference checks (pooled, tolerance {TOL:g}): "
        + ("all match" if checks_ok else "SOME DIFFER"),
        "",
        f"wrote {OUT_CSV} ({len(cols)} model columns) and {OUT_TXT}",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "fold", "question", "y"] + [c[0] for c in cols])
        for i in range(n):
            w.writerow([i, int(fold_of[i]), "\x1f".join(d["questions"][i]),
                        int(y[i])] + [f"{pred[i]:.8f}" for _, pred in cols])
    text = "\n".join(lines) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    if os.path.exists(CACHE):
        os.remove(CACHE)          # outputs are written; the cache is no longer needed
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
