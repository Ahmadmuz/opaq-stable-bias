#!/usr/bin/env python3
"""Held-out-studies check for the S1 and C3 blends (local check).

Question: do the S1 stack and the C3 blend keep their AUC when whole
studies (not only questions) are held out?

Design (same honest rule as the other rounds):
  - same 60,343 rows, top-third label of the `score` column, same 57-column
    feature recipe (rebuilt inside every split from the training rows
    only), same models: simple logistic (ridge 1.0), CatBoost depth 4,
    tuned net (128 units, 600 steps), hist GBDT (31 leaves), S1 stack
    (nested meta weights on training folds only), C3 = 0.5/0.5 log-odds
    average of 5-seed CatBoost depth 5 and the tuned net.
  - 5 folds by STUDY (7 of the 35 studies each; greedy balance by rows).
    A study is never split across folds, so every held-out fold has new
    studies and new people.
  - Because a held-out study has new people, a held-out row has no
    training-fold answers of that person: the 3 other-answer feature
    columns are (0, 0, missing=1) for every held-out row (checked). The
    models use only question and study facts for held-out rows.
  - one earlier answer: `one_same` = the person's pull rank on the first of
    their other questions (by name) inside the held-out study (0.5 when
    none). The literal training-fold-only baseline (`one_train`) is 0.5
    for every row here, because no held-out person has a training-fold
    answer; it is kept for the record.
  - 95% ranges: paired bootstrap, 1,000 resamples, seed 20261220. Primary:
    resample questions (the fixed rule). Extra: resample the 35 studies,
    because the study is the unit that is held out.

Run from the project root (needs catboost and scikit-learn; 5 workers):
    PYTHONPATH=/tmp/pylib_boost python3 scripts/local_holdout_study.py

Writes:
    out/local_holdout_studies.csv           OOF predictions, one row per row
    out/local_holdout_studies_summary.txt   tables, ranges, rule verdicts

Each finished split is kept in a temporary cache so a stopped run can
continue; the cache is removed when both output files are written.
"""
import csv
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402
import model_race as mr  # noqa: E402
import model_race_stack as ms  # noqa: E402
from model_race_cat_tune import SEED_BASE, bootstrap_multi  # noqa: E402

OUT_CSV = "out/local_holdout_studies.csv"
OUT_TXT = "out/local_holdout_studies_summary.txt"
CACHE = "out/local_holdout_studies_cache.pkl"
N_FOLDS = 5
N_SEEDS = 5
N_WORKERS = int(os.environ.get("HOLDOUT_WORKERS", "5"))
BEST5 = dict(iterations=300, depth=5, learning_rate=0.05, l2_leaf_reg=3.0)
FOLD_FMT = "  {:<4} {:>7} {:>6} {:>10} {:>7} {:>7} {:>5} {:>6}"

_D = {}


def data():
    """Rows, labels, features and the study folds (built once per process)."""
    if _D:
        return _D
    d = ms.load_all()
    questions = d["questions"]
    studies = [q[0] for q in questions]
    uniq = sorted(set(studies))
    assert len(uniq) == 35, len(uniq)
    cap = len(uniq) // N_FOLDS
    assert cap * N_FOLDS == len(uniq)
    rows = {s: 0 for s in uniq}
    for s in studies:
        rows[s] += 1
    order = sorted(uniq, key=lambda s: (-rows[s], s))
    tot = [0] * N_FOLDS
    cnt = [0] * N_FOLDS
    fmap = {}
    for s in order:
        cands = [f for f in range(N_FOLDS) if cnt[f] < cap]
        f = min(cands, key=lambda f: (tot[f], f))
        fmap[s] = f
        tot[f] += rows[s]
        cnt[f] += 1
    sfold = np.array([fmap[s] for s in studies], dtype=int)
    _D.update(d=d, studies=studies, sfold=sfold, fmap=fmap)
    return _D


def run_split(task):
    """Worker: one nested split (outer study fold k, inner fold j or None)."""
    k, j = task
    t0 = time.time()
    dd = data()
    d, sfold, y = dd["d"], dd["sfold"], dd["d"]["y"]
    if j is None:
        test_f = k
        train_mask = sfold != k
    else:
        test_f = j
        train_mask = (sfold != k) & (sfold != j)
    test_mask = sfold == test_f
    X = ms.split_features(d, train_mask)
    Xtr, ytr = X[train_mask], y[train_mask]
    rows = np.where(test_mask)[0]
    preds = {}
    for key in ms.MODEL_KEYS:
        p = ms.fit_base(key, Xtr, ytr, X[rows], test_f)
        assert np.all(np.isfinite(p)), key
        preds[key] = p.astype(np.float64)
    return {"k": k, "j": j, "rows": rows, "preds": preds,
            "seconds": time.time() - t0}


def cat5_task(task):
    """Worker: one seed x outer study fold of CatBoost depth 5 for C3."""
    from catboost import CatBoostClassifier
    s, k = task
    t0 = time.time()
    dd = data()
    d, sfold, y = dd["d"], dd["sfold"], dd["d"]["y"]
    train = sfold != k
    X = ms.split_features(d, train)
    m = CatBoostClassifier(
        loss_function="Logloss", verbose=False, allow_writing_files=False,
        thread_count=1, random_seed=SEED_BASE + 1000 * s + k, **BEST5)
    m.fit(X[train], y[train])
    rows = np.where(sfold == k)[0]
    p = m.predict_proba(X[rows])[:, 1]
    return {"s": s, "k": k, "rows": rows, "pred": p.astype(np.float64),
            "seconds": time.time() - t0}


def fmt_range(lo, hi):
    return f"[{lo:+.3f}, {hi:+.3f}]"


def main():
    t0 = time.time()
    dd = data()
    d = dd["d"]
    y, qid, rank = d["y"], d["qid"], d["rank"]
    questions, by_person, n = d["questions"], d["by_person"], d["n"]
    sfold, studies = dd["sfold"], dd["studies"]

    cells = pb.build_cells(pb.load_rows("out/opaq_clean.csv"))
    stype = {}
    for c in cells:
        stype[c["study"]] = c["type"]

    # ---- study folds: table and checks ------------------------------------
    fold_studies = {k: sorted(s for s in set(studies) if dd["fmap"][s] == k)
                    for k in range(N_FOLDS)}
    assert sorted(s for k in range(N_FOLDS) for s in fold_studies[k]) == \
        sorted(set(studies))
    fold_lines = [FOLD_FMT.format("fold", "studies", "rows", "questions",
                                  "people", "online", "lab", "class")]
    for k in range(N_FOLDS):
        te = sfold == k
        people = sum(1 for idx in by_person.values() if sfold[idx[0]] == k)
        qs = len(set(qid[te]))
        rows_k = int(te.sum())
        t1 = int(sum(1 for i in np.where(te)[0] if stype[studies[i]] == "1"))
        t2 = int(sum(1 for i in np.where(te)[0] if stype[studies[i]] == "2"))
        t3 = int(sum(1 for i in np.where(te)[0] if stype[studies[i]] == "3"))
        fold_lines.append(FOLD_FMT.format(
            k, len(fold_studies[k]), f"{rows_k:,}", f"{qs:,}", f"{people:,}",
            f"{t1:,}", f"{t2:,}", f"{t3:,}"))
    fold_lines_txt = "\n".join(fold_lines)
    study_txt = []
    for k in range(N_FOLDS):
        study_txt.append(f"  fold {k}: " + "; ".join(fold_studies[k]))

    # ---- leakage checks (all 5 study folds) -------------------------------
    for k in range(N_FOLDS):
        train = sfold != k
        te = ~train
        X = ms.split_features(d, train)
        assert np.all(X[te, -3] == 0.0), "other_mean not 0 for a held-out study"
        assert np.all(X[te, -2] == 0.0), "other_count not 0 for a held-out study"
        assert np.all(X[te, -1] == 1.0), "other_missing not 1 for a held-out study"
        assert X.shape[1] == 57, X.shape
        rank2 = rank.copy()
        rank2[te] = 12345.0
        X2 = ms.split_features(dict(d, rank=rank2), train)
        shift = float(np.max(np.abs(X2[te] - X[te])))
        assert shift == 0.0, shift
    print(f"[{time.time() - t0:.0f}s] study folds ready; leakage checks passed",
          flush=True)

    # ---- simple logistic (ridge 1.0) and one-answer baselines -------------
    simple = np.zeros(n)
    for k in range(N_FOLDS):
        train = sfold != k
        te = sfold == k
        X = ms.split_features(d, train)
        sXtr, sXte = mr.std_fit(X[train], X[te])
        w = pb.fit_logistic(sXtr, y[train], lam=1.0)
        simple[te] = pb.predict(sXte, w)
    assert np.all(np.isfinite(simple))

    one_train = np.full(n, 0.5)     # training-fold answers only
    one_same = np.full(n, 0.5)      # first other question in the same study
    for idx in by_person.values():
        for k in range(N_FOLDS):
            test = [i for i in idx if sfold[i] == k]
            train = [i for i in idx if sfold[i] != k]
            if not test:
                continue
            if train:
                j0 = min(train, key=lambda j: questions[j])
                for i in test:
                    one_train[i] = rank[j0]
            for i in test:
                oth = [j for j in test if j != i]
                if oth:
                    one_same[i] = rank[min(oth, key=lambda j: questions[j])]
    assert np.all(one_train == 0.5), "one_train should be 0.5 for study folds"

    # ---- 25 nested splits (5 outer study folds + 20 inner) ----------------
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as f:
            cache = pickle.load(f)
        print(f"[{time.time() - t0:.0f}s] cache: {len(cache)} entries", flush=True)

    def save_cache():
        with open(CACHE + ".tmp", "wb") as f:
            pickle.dump(cache, f)
        os.replace(CACHE + ".tmp", CACHE)

    tasks = [(k, None) for k in range(N_FOLDS)]
    tasks += [(k, j) for k in range(N_FOLDS) for j in range(N_FOLDS)
              if j != k]
    assert len(tasks) == 25
    results = {}
    for t in tasks:
        key = f"s1_{t[0]}_{t[1]}"
        if key in cache:
            results[t] = cache[key]
    todo = [t for t in tasks if t not in results]
    if results:
        print(f"  {len(results)} of 25 splits from cache; {len(todo)} to do",
              flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=N_WORKERS,
                                 mp_context=get_context("spawn")) as ex:
            futs = [ex.submit(run_split, t) for t in todo]
            for fut in as_completed(futs):
                res = fut.result()
                t = (res["k"], res["j"])
                results[t] = res
                cache[f"s1_{t[0]}_{t[1]}"] = res
                save_cache()
                tag = (f"outer {res['k']} test "
                       f"{res['j'] if res['j'] is not None else res['k']}")
                print(f"  done {tag:<16} ({res['seconds']:.0f}s) "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    print(f"  all 25 nested splits ready ({time.time() - t0:.0f}s)", flush=True)

    outer = {key: np.full(n, np.nan) for key in ms.MODEL_KEYS}
    for k in range(N_FOLDS):
        res = results[(k, None)]
        assert len(res["rows"]) == int((sfold == k).sum())
        for key in ms.MODEL_KEYS:
            outer[key][res["rows"]] = res["preds"][key]
    for key in ms.MODEL_KEYS:
        assert np.all(np.isfinite(outer[key])), key

    inner = {k: {key: np.full(n, np.nan) for key in ms.MODEL_KEYS}
             for k in range(N_FOLDS)}
    for k in range(N_FOLDS):
        for j in range(N_FOLDS):
            if j == k:
                continue
            res = results[(k, j)]
            for key in ms.MODEL_KEYS:
                inner[k][key][res["rows"]] = res["preds"][key]
        for key in ms.MODEL_KEYS:
            rows_tr = sfold != k
            assert np.all(np.isfinite(inner[k][key][rows_tr])), (k, key)

    # ---- S1: nested meta weights, one set per outer study fold ------------
    s1 = np.full(n, np.nan)
    w_lines = []
    for k in range(N_FOLDS):
        rows_tr = np.where(sfold != k)[0]
        rows_te = np.where(sfold == k)[0]
        Z_tr = np.column_stack([ms.logit(inner[k][key][rows_tr])
                                for key in ("cat", "net")])
        mu, sd, keep, w = ms.meta_fit(Z_tr, y[rows_tr])
        Z_te = np.column_stack([ms.logit(outer[key][rows_te])
                                for key in ("cat", "net")])
        s1[rows_te] = ms.meta_apply(Z_te, mu, sd, keep, w)
        _, beta = ms.raw_weights(mu, sd, keep, w)
        w_lines.append(f"  fold {k}: cat {beta[0]:+.3f}, net {beta[1]:+.3f}")
        print(f"  S1 outer {k} raw weights cat {beta[0]:+.3f}, "
              f"net {beta[1]:+.3f}", flush=True)
    assert np.all(np.isfinite(s1))

    # ---- C3: 5-seed CatBoost depth 5 + tuned net, fixed 0.5/0.5 -----------
    c5 = {}
    for s in range(N_SEEDS):
        for k in range(N_FOLDS):
            key = f"cat5_{s}_{k}"
            if key in cache:
                c5[(s, k)] = cache[key]
    todo5 = [(s, k) for s in range(N_SEEDS) for k in range(N_FOLDS)
             if (s, k) not in c5]
    if todo5:
        with ProcessPoolExecutor(max_workers=N_WORKERS,
                                 mp_context=get_context("spawn")) as ex:
            futs = [ex.submit(cat5_task, t) for t in todo5]
            for fut in as_completed(futs):
                res = fut.result()
                c5[(res["s"], res["k"])] = res
                cache[f"cat5_{res['s']}_{res['k']}"] = res
                save_cache()
                tag = f"cat5 seed {res['s']} fold {res['k']}"
                print(f"  done {tag:<20} ({res['seconds']:.0f}s) "
                      f"[{time.time() - t0:.0f}s]", flush=True)
    assert len(c5) == N_SEEDS * N_FOLDS
    cat5 = np.full(n, np.nan)
    for k in range(N_FOLDS):
        rows_k = c5[(0, k)]["rows"]
        ps = []
        for s in range(N_SEEDS):
            assert np.array_equal(c5[(s, k)]["rows"], rows_k)
            ps.append(c5[(s, k)]["pred"])
        cat5[rows_k] = np.mean(ps, axis=0)
    assert np.all(np.isfinite(cat5))
    c3 = mr.sigmoid(0.5 * ms.logit(cat5) + 0.5 * ms.logit(outer["net"]))
    assert np.all(np.isfinite(c3))

    # ---- AUCs -------------------------------------------------------------
    names = ["one_train", "one_same", "simple", "cat4", "net", "hist",
             "cat5", "s1", "c3"]
    preds = {"one_train": one_train, "one_same": one_same, "simple": simple,
             "cat4": outer["cat"], "net": outer["net"], "hist": outer["hist"],
             "cat5": cat5, "s1": s1, "c3": c3}
    auc = {nm: pb.auc(y, preds[nm]) for nm in names}
    fold_auc = {}
    for nm in ("one_same", "simple", "cat4", "net", "hist", "cat5", "s1", "c3"):
        fold_auc[nm] = [pb.auc(y[sfold == k], preds[nm][sfold == k])
                        for k in range(N_FOLDS)]
    print(f"[{time.time() - t0:.0f}s] AUCs: " +
          ", ".join(f"{nm} {auc[nm]:.4f}" for nm in names), flush=True)

    # ---- paired bootstrap: over questions (fixed rule) and over studies ---
    study_cluster = np.array(studies)
    s1_q_lo, s1_q_hi, s1_q = bootstrap_multi(
        y, s1, {"one_same": one_same, "one_train": one_train,
                "simple": simple, "cat4": outer["cat"], "net": outer["net"],
                "hist": outer["hist"], "cat5": cat5, "c3": c3}, qid)
    c3_q_lo, c3_q_hi, c3_q = bootstrap_multi(
        y, c3, {"one_same": one_same, "one_train": one_train,
                "simple": simple, "cat4": outer["cat"], "net": outer["net"],
                "hist": outer["hist"], "cat5": cat5, "s1": s1}, qid)
    sm_q_lo, sm_q_hi, sm_q = bootstrap_multi(
        y, simple, {"one_same": one_same, "one_train": one_train}, qid)
    ci_q = {"s1": (s1_q_lo, s1_q_hi), "c3": (c3_q_lo, c3_q_hi),
            "simple": (sm_q_lo, sm_q_hi)}
    for nm in ("one_same", "cat4", "net", "hist", "cat5"):
        ci_q[nm] = tuple(bootstrap_multi(y, preds[nm], {}, qid)[:2])

    s1_s_lo, s1_s_hi, s1_s = bootstrap_multi(
        y, s1, {"one_same": one_same, "simple": simple,
                "cat4": outer["cat"], "net": outer["net"], "c3": c3},
        study_cluster)
    c3_s_lo, c3_s_hi, c3_s = bootstrap_multi(
        y, c3, {"one_same": one_same, "simple": simple,
                "cat4": outer["cat"], "net": outer["net"], "s1": s1},
        study_cluster)
    print(f"[{time.time() - t0:.0f}s] bootstraps done", flush=True)

    # ---- rule verdicts -----------------------------------------------------
    def beats(model, other, d_q):
        a, b = auc[model], auc[other]
        lo, hi = d_q[other]
        if a > b + 1e-12 and lo > 0.0:
            return f"{model} clearly higher (beats)"
        if b > a + 1e-12 and hi < 0.0:
            return f"{other} clearly higher"
        return "not clearly different"

    s1_pass_same = (auc["s1"] > auc["simple"] + 1e-12) and s1_q["one_same"][0] > 0
    s1_pass_train = (auc["s1"] > auc["simple"] + 1e-12) and s1_q["one_train"][0] > 0
    c3_pass_same = (auc["c3"] > auc["simple"] + 1e-12) and c3_q["one_same"][0] > 0
    c3_pass_train = (auc["c3"] > auc["simple"] + 1e-12) and c3_q["one_train"][0] > 0
    sm_pass_same = (auc["simple"] > 0.5 + 1e-12) and sm_q["one_same"][0] > 0

    lines = [
        "Held-out-studies check for S1 and C3 (local check)",
        "Same 60,343 rows, `score` column, top-third label, same 57-column",
        "feature recipe (rebuilt inside each split from the training rows only),",
        "same models as Round 7/8 (simple logistic ridge 1.0; CatBoost depth 4;",
        "tuned net 128 units/600 steps; hist GBDT 31 leaves; S1 stack with nested",
        "weights; C3 = 0.5/0.5 log-odds average of 5-seed CatBoost depth 5 and",
        "the tuned net).",
        "Folds: 5 folds by STUDY (7 of the 35 studies each, greedy balance by",
        "rows; no study is split). Every held-out fold has new studies and new",
        "people. A held-out person has no training-fold answer, so the 3",
        "other-answer features are (0, 0, missing=1) for every held-out row",
        "(checked); the models use only question and study facts for held-out",
        "rows.",
        "one earlier answer: one_same = the person's pull rank on the first of",
        "their other questions (by name) inside the held-out study (0.5 when",
        "none). one_train = the literal training-fold-only baseline: 0.5 for",
        "every row under study folds (no held-out person has a training-fold",
        "answer).",
        "95% range: paired bootstrap, 1,000 resamples, seed 20261220; primary",
        "over questions (the fixed rule), extra over the 35 studies (the unit",
        "that is held out).",
        "",
        "STUDY FOLDS (7 studies each)",
        fold_lines_txt,
        "",
        "Studies per fold:",
        *study_txt,
        "",
        "CHECKS (all passed)",
        "  - every study is in exactly one fold; rows in the 5 folds add to 60,343",
        "  - held-out rows: other-answer features = (0, 0, missing=1) in all 5 folds",
        "  - replacing held-out pull ranks with 12345 changed no feature value",
        "    (max shift 0.0) in all 5 folds",
        f"  - one_train is 0.5 for all {n:,} rows (training-fold-only baseline)",
        "",
        "POOLED AUC (5 held-out-study folds; 60,343 rows; 351 questions)",
        f"  {'model':<10} {'AUC':>8}  {'95% range (questions)':<24} folds 0-4",
    ]
    for nm in names:
        lo, hi = ci_q.get(nm, (float("nan"), float("nan")))
        fa = fold_auc.get(nm)
        fa_txt = " ".join(f"{v:.4f}" for v in fa) if fa else "-"
        rng = f"[{lo:.3f}, {hi:.3f}]" if nm in ci_q else "n/a"
        lines.append(f"  {nm:<10} {auc[nm]:>8.6f}  {rng:<24} {fa_txt}")

    lines += [
        "",
        "PAIRED GAPS, resampling QUESTIONS (primary; the fixed rule)",
        "  comparison                         gap      95% range        verdict",
    ]
    for nm in ("one_same", "one_train", "simple", "cat4", "net", "hist",
               "cat5", "c3"):
        lo, hi = s1_q[nm]
        lines.append(f"  S1 - {nm:<12} {auc['s1'] - auc[nm]:>+9.4f}  {fmt_range(lo, hi):<16} "
                     f"{beats('s1', nm, s1_q)}")
    for nm in ("one_same", "one_train", "simple", "cat4", "net", "hist",
               "cat5", "s1"):
        lo, hi = c3_q[nm]
        lines.append(f"  C3 - {nm:<12} {auc['c3'] - auc[nm]:>+9.4f}  {fmt_range(lo, hi):<16} "
                     f"{beats('c3', nm, c3_q)}")
    for nm in ("one_same", "one_train"):
        lo, hi = sm_q[nm]
        lines.append(f"  simple - {nm:<8} {auc['simple'] - auc[nm]:>+9.4f}  "
                     f"{fmt_range(lo, hi):<16}")

    lines += [
        "",
        "PAIRED GAPS, resampling STUDIES (extra; 35 study clusters)",
        "  comparison                         gap      95% range        verdict",
    ]
    for nm in ("one_same", "simple", "cat4", "net", "c3"):
        lo, hi = s1_s[nm]
        lines.append(f"  S1 - {nm:<12} {auc['s1'] - auc[nm]:>+9.4f}  {fmt_range(lo, hi):<16} "
                     f"{beats('s1', nm, s1_s)}")
    for nm in ("one_same", "simple", "cat4", "net", "s1"):
        lo, hi = c3_s[nm]
        lines.append(f"  C3 - {nm:<12} {auc['c3'] - auc[nm]:>+9.4f}  {fmt_range(lo, hi):<16} "
                     f"{beats('c3', nm, c3_s)}")
    lines += [
        f"  S1 95% range (studies) [{s1_s_lo:.3f}, {s1_s_hi:.3f}]   "
        f"C3 95% range (studies) [{c3_s_lo:.3f}, {c3_s_hi:.3f}]",
        "",
        "S1 raw log-odds weights per outer fold (cat, net):",
        *w_lines,
        "",
        "HONEST RULE (same as earlier rounds; one earlier answer = one_same)",
        f"  S1 vs the simple model: {'PASSES' if s1_pass_same else 'FAILS'} "
        f"(AUC {auc['s1']:.6f} vs {auc['simple']:.6f}; gap to one_same "
        f"{fmt_range(*s1_q['one_same'])})",
        f"  C3 vs the simple model: {'PASSES' if c3_pass_same else 'FAILS'} "
        f"(AUC {auc['c3']:.6f} vs {auc['simple']:.6f}; gap to one_same "
        f"{fmt_range(*c3_q['one_same'])})",
        f"  (with the training-fold-only one_train = .5: S1 "
        f"{'passes' if s1_pass_train else 'fails'}, C3 "
        f"{'passes' if c3_pass_train else 'fails'}; simple "
        f"{'passes' if sm_pass_same else 'fails'} vs one_same)",
        f"  S1 vs CatBoost depth 4: {beats('s1', 'cat4', s1_q)}",
        f"  C3 vs CatBoost depth 4: {beats('c3', 'cat4', c3_q)}",
        f"  S1 vs tuned net:        {beats('s1', 'net', s1_q)}",
        f"  C3 vs tuned net:        {beats('c3', 'net', c3_q)}",
        f"  S1 vs C3:               {beats('s1', 'c3', s1_q)}",
        "",
        f"wrote {OUT_CSV} ({n:,} rows) and {OUT_TXT}",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(text)

    cols = [("one_train", one_train), ("one_same", one_same),
            ("simple", simple), ("cat4", outer["cat"]), ("net", outer["net"]),
            ("hist", outer["hist"]), ("cat5", cat5), ("s1", s1), ("c3", c3)]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "fold", "study", "question", "y"]
                   + [c[0] for c in cols])
        for i in range(n):
            w.writerow([i, int(sfold[i]), questions[i][0],
                        "\x1f".join(questions[i]), int(y[i])]
                       + [f"{p[i]:.8f}" for _, p in cols])
    if os.path.exists(CACHE):
        os.remove(CACHE)          # outputs are written; cache no longer needed
    print(text)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
