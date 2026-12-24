#!/usr/bin/env python3
"""Task 4 extra check: top third within each anchor group (fairer label).

The main result labels the top third of pull across the whole question.
check_anchor_within_question.py showed that people who saw a low anchor
(anchor_pos < .25) and people who saw a high anchor (anchor_pos > .75)
differ in how many of them fall in that top third. This check asks: if the
top third is formed INSIDE each anchor group instead (the same 240 questions
with at least 10 people in each group), what is the low-vs-high label
balance, and what are the AUCs of the simple logistic model, CatBoost depth 4
and S1?

Not a replacement for the main result; it is an extra robustness check.

Writes:
  out/local_anchor_fair_label_per_question.csv
  out/local_anchor_fair_label_oof.csv
  out/local_anchor_fair_label_summary.txt
Run from the project root (needs catboost and scikit-learn; 4 workers):
  PYTHONPATH=/tmp/pylib_boost python3 scripts/local_anchor_fair_label.py
"""
import csv
import math
import os
import random
import sys
import time
import zlib
from collections import defaultdict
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
from model_race_cat_tune import bootstrap_multi  # noqa: E402  (1,000 resamples)

OUT_PERQ = "out/local_anchor_fair_label_per_question.csv"
OUT_OOF = "out/local_anchor_fair_label_oof.csv"
OUT_TXT = "out/local_anchor_fair_label_summary.txt"
N_FOLDS = 5
N_WORKERS = 4
SCORE = "score"
LOW_MAX = 0.25
HIGH_MIN = 0.75
MIN_PER_GROUP = 10
KEYS = ("cat", "net")
_CACHE = {}


def sign_test_two_sided(n_pos, n_neg):
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(n_pos, n_neg) + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def fair_top_third(cells, score, groups):
    """Top third of pull inside each (question, group); same tie rule as pb.top_third."""
    n = len(cells)
    y = np.zeros(n)
    by_qg = defaultdict(list)
    for i, c in enumerate(cells):
        by_qg[(c["question"], groups[i])].append(i)
    for (q, g), idx in by_qg.items():
        vals = np.array([cells[i]["pulls"][score] for i in idx], dtype=float)
        m = len(idx)
        k = max(1, int(round(m / 3.0)))
        tie_seed = pb.SEED ^ (zlib.crc32(
            (q[0] + "\x1f" + q[1] + "\x1f" + g).encode("utf-8")) & 0xFFFFFFFF)
        tie_rng = random.Random(tie_seed)
        jitter = [tie_rng.random() for _ in range(m)]
        order = sorted(range(m), key=lambda j: (-vals[j], jitter[j]))
        for j in order[:k]:
            y[idx[j]] = 1.0
    return y


def build_fair_data():
    """Restricted rows, fair labels, folds and fold features (cached per process)."""
    if _CACHE.get("ready"):
        return _CACHE
    rows = pb.load_rows("out/opaq_clean.csv")
    cells_all = pb.build_cells(rows)
    assert len(cells_all) == 60_343, len(cells_all)
    y_main, _rank_main = pb.top_third(cells_all, SCORE)
    byq = defaultdict(list)
    for i, c in enumerate(cells_all):
        byq[c["question"]].append(i)
    keep, groups = [], []
    main_stats = []
    for q in sorted(byq):
        idx = byq[q]
        pos = np.array([cells_all[i]["anchor_pos"] for i in idx])
        lo = pos < LOW_MAX
        hi = pos > HIGH_MIN
        if int(lo.sum()) >= MIN_PER_GROUP and int(hi.sum()) >= MIN_PER_GROUP:
            r0 = float(y_main[idx][lo].mean())
            r1 = float(y_main[idx][hi].mean())
            main_stats.append((q, int(lo.sum()), int(hi.sum()), r0, r1))
            for j, i in enumerate(idx):
                if lo[j]:
                    keep.append(i)
                    groups.append("low")
                elif hi[j]:
                    keep.append(i)
                    groups.append("high")
    keep = np.array(keep, dtype=int)
    cells = [cells_all[i] for i in keep]
    n = len(cells)
    # Main labels on the same rows (for the balance comparison).
    y_main_keep = y_main[keep]
    # Fair labels: top third inside each (question, group).
    y_fair = fair_top_third(cells, SCORE, groups)
    # Pull ranks inside the question among these rows (same as Round 8 subsets).
    _, rank = pb.top_third(cells, SCORE)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng = random.Random(pb.SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    Xb = pb.base_matrix(cells)
    n_cols = Xb.shape[1] + 3
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)
    d = {"rank": rank, "by_person": by_person, "n": n, "Xb": Xb}
    one_item = np.full(n, 0.5)
    outer_X = {}
    for f in range(N_FOLDS):
        om, oc, omiss, oi = pb.other_features(rank, by_person, questions, fold_of, f)
        outer_X[f] = np.column_stack([Xb, om, oc, omiss])
        one_item[fold_of == f] = oi[fold_of == f]
        assert np.allclose(ms.split_features(d, fold_of != f, n_cols=n_cols),
                           outer_X[f])
        rank2 = rank.copy()
        rank2[fold_of == f] = 12345.0
        X2 = ms.split_features(dict(d, rank=rank2), fold_of != f, n_cols=n_cols)
        assert float(np.max(np.abs(X2 - outer_X[f]))) == 0.0
    qid = np.array([q[0] + "\x1f" + q[1] for q in questions])
    _CACHE.update({
        "ready": True, "cells": cells, "n": n, "groups": groups, "keep": keep,
        "y_fair": y_fair, "y_main_keep": y_main_keep, "d": d, "rank": rank,
        "questions": questions, "fold_of": fold_of, "n_cols": n_cols,
        "one_item": one_item, "outer_X": outer_X, "qid": qid,
        "main_stats": main_stats,
    })
    return _CACHE


def s1_split_task(task):
    """Worker: one nested S1 split (outer fold k, inner fold j or None)."""
    k, j = task
    s = build_fair_data()
    fold_of, y = s["fold_of"], s["y_fair"]
    if j is None:
        test_f = k
        train_mask = fold_of != k
    else:
        test_f = j
        train_mask = (fold_of != k) & (fold_of != j)
    X = ms.split_features(s["d"], train_mask, n_cols=s["n_cols"])
    rows = np.where(fold_of == test_f)[0]
    preds = {}
    for key in KEYS:
        p = ms.fit_base(key, X[train_mask], y[train_mask], X[rows], test_f)
        assert np.all(np.isfinite(p)), key
        preds[key] = p.astype(np.float64)
    return {"k": k, "j": j, "rows": rows, "preds": preds}


def main():
    t0 = time.time()
    s = build_fair_data()
    cells, n, groups = s["cells"], s["n"], s["groups"]
    y_fair, y_main_keep = s["y_fair"], s["y_main_keep"]
    fold_of, qid = s["fold_of"], s["qid"]
    low_mask = np.array([g == "low" for g in groups])
    high_mask = ~low_mask
    n_q = len({c["question"] for c in cells})
    assert n_q == 240 and int(low_mask.sum()) == 22_258 and int(high_mask.sum()) == 22_145
    print(f"[{time.time() - t0:.0f}s] fair-label rows: {n:,} "
          f"(low {int(low_mask.sum()):,}, high {int(high_mask.sum()):,}), "
          f"{n_q} questions, {s['n_cols']} features", flush=True)

    # ---- label balance per question: main label vs fair label --------------
    per_q = defaultdict(lambda: {"low": [], "high": []})
    for i, c in enumerate(cells):
        per_q[c["question"]][groups[i]].append(i)
    rows_q = []
    for q in sorted(per_q):
        idx_low = per_q[q]["low"]
        idx_high = per_q[q]["high"]
        fm_low = float(y_fair[idx_low].mean())
        fm_high = float(y_fair[idx_high].mean())
        mo_low = float(y_main_keep[idx_low].mean())
        mo_high = float(y_main_keep[idx_high].mean())
        rows_q.append({
            "study": q[0], "question": q[1], "n_low": len(idx_low),
            "n_high": len(idx_high),
            "fair_low_share": fm_low, "fair_high_share": fm_high,
            "fair_diff_low_minus_high": fm_low - fm_high,
            "main_low_share": mo_low, "main_high_share": mo_high,
            "main_diff_low_minus_high": mo_low - mo_high,
        })

    def balance(key_low, key_high, diff_key):
        low = [r[key_low] for r in rows_q]
        high = [r[key_high] for r in rows_q]
        diffs = [r[diff_key] for r in rows_q]
        lw = sum(1 for r in rows_q if r[diff_key] > 0)
        hw = sum(1 for r in rows_q if r[diff_key] < 0)
        w = [r["n_low"] + r["n_high"] for r in rows_q]
        wdiff = sum(wi * d for wi, d in zip(w, diffs)) / sum(w)
        pooled_low = sum(r["n_low"] * r[key_low] for r in rows_q) / sum(r["n_low"] for r in rows_q)
        pooled_high = sum(r["n_high"] * r[key_high] for r in rows_q) / sum(r["n_high"] for r in rows_q)
        return {
            "mean_low": sum(low) / len(low), "mean_high": sum(high) / len(high),
            "mean_diff": sum(diffs) / len(diffs), "low_higher": lw,
            "high_higher": hw, "ties": len(rows_q) - lw - hw,
            "sign_p": sign_test_two_sided(lw, hw), "weighted_diff": wdiff,
            "pooled_low": pooled_low, "pooled_high": pooled_high,
        }

    b_fair = balance("fair_low_share", "fair_high_share", "fair_diff_low_minus_high")
    b_main = balance("main_low_share", "main_high_share", "main_diff_low_minus_high")
    # The main-label numbers on these rows must match anchor_within_question.txt.
    assert abs(b_main["mean_low"] - 0.375) < 0.001, b_main
    assert abs(b_main["mean_high"] - 0.288) < 0.001, b_main
    assert b_main["low_higher"] == 140, b_main
    assert abs(b_main["weighted_diff"] + 0.018) < 0.001, b_main

    cols = ["study", "question", "n_low", "n_high", "fair_low_share",
            "fair_high_share", "fair_diff_low_minus_high", "main_low_share",
            "main_high_share", "main_diff_low_minus_high"]
    with open(OUT_PERQ, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows_q:
            rr = dict(r)
            for k in cols:
                if k not in ("study", "question", "n_low", "n_high"):
                    rr[k] = f"{r[k]:.6f}"
            w.writerow(rr)

    # ---- models: simple logistic, CatBoost depth 4, S1 ----------------------
    simple = np.zeros(n)
    for f in range(N_FOLDS):
        te = fold_of == f
        X = s["outer_X"][f]
        fd = {"f": f, "te": te, "ytr": y_fair[~te]}
        fd["sXtr"], fd["sXte"] = mr.std_fit(X[~te], X[te])
        simple[te] = mr.logistic_full(fd, 1.0)

    tasks = [(k, None) for k in range(N_FOLDS)]
    tasks += [(k, j) for k in range(N_FOLDS) for j in range(N_FOLDS) if j != k]
    assert len(tasks) == 25
    results = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS,
                             mp_context=get_context("spawn")) as ex:
        for res in ex.map(s1_split_task, tasks):
            results[(res["k"], res["j"])] = res
            print(f"  done split outer {res['k']} test "
                  f"{res['j'] if res['j'] is not None else res['k']} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    outer = {key: np.full(n, np.nan) for key in KEYS}
    for k in range(N_FOLDS):
        res = results[(k, None)]
        for key in KEYS:
            outer[key][res["rows"]] = res["preds"][key]
    inner = {k: {key: np.full(n, np.nan) for key in KEYS} for k in range(N_FOLDS)}
    for k in range(N_FOLDS):
        for j in range(N_FOLDS):
            if j == k:
                continue
            res = results[(k, j)]
            for key in KEYS:
                inner[k][key][res["rows"]] = res["preds"][key]
    s1 = np.full(n, np.nan)
    w_log = []
    for k in range(N_FOLDS):
        rows_tr = np.where(fold_of != k)[0]
        rows_te = np.where(fold_of == k)[0]
        Z_tr = np.column_stack([ms.logit(inner[k][key][rows_tr]) for key in KEYS])
        mu, sd, keep, w = ms.meta_fit(Z_tr, y_fair[rows_tr])
        Z_te = np.column_stack([ms.logit(outer[key][rows_te]) for key in KEYS])
        s1[rows_te] = ms.meta_apply(Z_te, mu, sd, keep, w)
        _, beta = ms.raw_weights(mu, sd, keep, w)
        w_log.append((k, float(beta[0]), float(beta[1])))
        print(f"  S1 outer {k} raw weights cat {beta[0]:+.3f}, net {beta[1]:+.3f}",
              flush=True)
    assert np.all(np.isfinite(s1)) and np.all(np.isfinite(outer["cat"]))
    cat, net, one_item = outer["cat"], outer["net"], s["one_item"]

    auc = {"simple": pb.auc(y_fair, simple), "cat": pb.auc(y_fair, cat),
           "net": pb.auc(y_fair, net), "s1": pb.auc(y_fair, s1),
           "one": pb.auc(y_fair, one_item)}
    fold_auc = {name: [pb.auc(y_fair[fold_of == k], p[fold_of == k])
                       for k in range(N_FOLDS)]
                for name, p in (("simple", simple), ("cat", cat), ("s1", s1))}
    s1_lo, s1_hi, d_s1 = bootstrap_multi(
        y_fair, s1, {"one": one_item, "cat": cat, "net": net, "simple": simple}, qid)
    cat_lo, cat_hi, d_cat = bootstrap_multi(
        y_fair, cat, {"one": one_item, "s1": s1}, qid)
    # Honest rule (same as earlier rounds; the simple model replaces "one" only
    # through the paired range for AUC(model) - AUC(one earlier answer)).
    s1_passes_simple = (auc["s1"] > auc["simple"] + 1e-12) and d_s1["one"][0] > 0.0
    s1_beats_cat = (auc["s1"] > auc["cat"] + 1e-12) and d_s1["cat"][0] > 0.0
    cat_beats_s1 = (auc["cat"] > auc["s1"] + 1e-12) and d_s1["cat"][1] < 0.0
    cat_passes_simple = (auc["cat"] > auc["simple"] + 1e-12) and d_cat["one"][0] > 0.0

    with open(OUT_OOF, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "fold", "question", "anchor_group", "y_fair",
                    "simple", "cat4", "net", "one", "s1"])
        for j in range(n):
            i = int(s["keep"][j])
            w.writerow([i, int(fold_of[j]),
                        "\x1f".join(s["questions"][j]), groups[j],
                        int(y_fair[j]), f"{simple[j]:.8f}", f"{cat[j]:.8f}",
                        f"{net[j]:.8f}", f"{one_item[j]:.8f}", f"{s1[j]:.8f}"])

    lines = [
        "Fairer-label extra check: top third within each anchor group",
        "Rows: the 240 questions from check_anchor_within_question.py (at least 10",
        "people with anchor_pos < .25 and 10 with anchor_pos > .75); only the low",
        f"and high anchor rows are kept: {n:,} rows (low {int(low_mask.sum()):,}, "
        f"high {int(high_mask.sum()):,}).",
        "Label (fair): top third of pull (score column) INSIDE each (question,",
        "anchor group) instead of across the question. Same 57-column feature",
        "recipe, same 5 folds by question (re-shuffled inside this set, seed",
        "20261220) and same models as Round 7/8 (4 workers, nested S1 weights).",
        "This is an extra check, not a replacement for the main result.",
        "",
        "LABEL BALANCE (share of rows labelled 1, averaged over the 240 questions):",
        f"  main label (top third across the question): low {b_main['mean_low']:.3f}, "
        f"high {b_main['mean_high']:.3f}, mean diff {b_main['mean_diff']:+.3f}; "
        f"low higher in {b_main['low_higher']} of 240 (sign p {b_main['sign_p']:.2g})",
        f"    pooled share: low {b_main['pooled_low']:.3f}, high {b_main['pooled_high']:.3f}; "
        f"size-weighted diff {b_main['weighted_diff']:+.3f}",
        f"  fair label (top third inside each group):  low {b_fair['mean_low']:.3f}, "
        f"high {b_fair['mean_high']:.3f}, mean diff {b_fair['mean_diff']:+.3f}; "
        f"low higher in {b_fair['low_higher']} of 240, high higher in {b_fair['high_higher']}, "
        f"ties {b_fair['ties']} (sign p {b_fair['sign_p']:.2g})",
        f"    pooled share: low {b_fair['pooled_low']:.3f}, high {b_fair['pooled_high']:.3f}; "
        f"size-weighted diff {b_fair['weighted_diff']:+.3f}",
        f"  total label-1 rows: fair {int(y_fair.sum()):,} of {n:,}; "
        f"main label on the same rows {int(y_main_keep.sum()):,}",
        "",
        "AUC on the fair label (same rows and folds):",
        f"  simple logistic (ridge 1.0)   {auc['simple']:.6f}   folds "
        + " ".join(f"{v:.4f}" for v in fold_auc["simple"]),
        f"  CatBoost, depth 4             {auc['cat']:.6f}   folds "
        + " ".join(f"{v:.4f}" for v in fold_auc["cat"]),
        f"  S1 stack (CatBoost + net)     {auc['s1']:.6f}   folds "
        + " ".join(f"{v:.4f}" for v in fold_auc["s1"]),
        f"  (tuned neural net, 128/600    {auc['net']:.6f})",
        f"  (one earlier answer           {auc['one']:.6f})",
        "",
        "Paired question bootstrap (1,000 resamples over the 240 questions):",
        f"  S1 95% range [{s1_lo:.3f}, {s1_hi:.3f}]; S1 - one item "
        f"{auc['s1'] - auc['one']:+.3f} [{d_s1['one'][0]:+.3f}, {d_s1['one'][1]:+.3f}]"
        f"  -> {'PASSES' if s1_passes_simple else 'does not pass'} vs the simple model",
        f"  S1 - CatBoost depth 4 {auc['s1'] - auc['cat']:+.3f} "
        f"[{d_s1['cat'][0]:+.3f}, {d_s1['cat'][1]:+.3f}]",
        f"  S1 - simple logistic  {auc['s1'] - auc['simple']:+.3f} "
        f"[{d_s1['simple'][0]:+.3f}, {d_s1['simple'][1]:+.3f}]",
        f"  S1 - tuned net        {auc['s1'] - auc['net']:+.3f} "
        f"[{d_s1['net'][0]:+.3f}, {d_s1['net'][1]:+.3f}]",
        f"  CatBoost 95% range [{cat_lo:.3f}, {cat_hi:.3f}]; CatBoost - one item "
        f"{auc['cat'] - auc['one']:+.3f} [{d_cat['one'][0]:+.3f}, {d_cat['one'][1]:+.3f}]"
        f"  -> {'PASSES' if cat_passes_simple else 'does not pass'} vs the simple model",
        f"  CatBoost - S1 {auc['cat'] - auc['s1']:+.3f} "
        f"[{d_cat['s1'][0]:+.3f}, {d_cat['s1'][1]:+.3f}]",
        "",
        "Honest-rule result on the fair label: S1 "
        + ("beats" if s1_beats_cat else ("loses to" if cat_beats_s1 else "is not clearly different from"))
        + " CatBoost, depth 4; S1 "
        + ("passes" if s1_passes_simple else "does not pass")
        + " vs the simple model (rule: AUC higher and paired 95% range for the gap "
        "to one earlier answer fully above 0).",
        "S1 raw-log-odds weights per fold (cat, net): "
        + "; ".join(f"{k}: {a:+.3f}, {b:+.3f}" for k, a, b in w_log),
        "",
        f"wrote {OUT_PERQ} and {OUT_OOF}",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
