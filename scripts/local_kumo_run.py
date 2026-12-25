#!/usr/bin/env python3
"""Local Kumo Tabular run on the OpAQ top-third task (Task 3).

Run with the Kumo venv (Python 3.12, torch, structured-data-models):
    HF_HOME=/tmp/hf_kumo /tmp/kumo_env/bin/python scripts/local_kumo_run.py ...

Same 60,343 person-question rows, score-column top-third label, 57 features
(built from training rows only) and 5 folds by question (seed 20261220) as
Round 8. One table only (Kumo Tabular; no relational model).

Modes
  inner    Tuning on a validation split INSIDE the training folds:
           context and fit on question folds 1, 2 and 3 (36,887 rows);
           validate on question fold 4 (11,273 rows, 70 questions).
           Outer fold 0 is not used at all. One run per call; each run is
           appended as one line to out/local_kumo_tuning.jsonl.
  final    Fixed setting (given on the command line): for each held-out fold
           k, build the features from the 4 training folds, sample a context
           of --context rows from the 4 training folds (seed 20261220), fit
           once, then predict ALL rows of fold k in batches of --batch.
           Writes out/local_kumo_full_fold<k>.json and ..._pred.csv.
  smoke    Small one-off run on fold 0 (context/query sizes from the command
           line) to check the device and the API. Writes
           out/local_kumo_smoke_<tag>.json.
  combine  Pool the 5 fold prediction files, compute fold AUCs, pooled AUC,
           the question-bootstrap 95% range, and paired gaps against the
           reference models in out/local_refs_oof.csv (if present).
           Writes out/local_kumo_full_summary.txt.
"""
import argparse
import csv
import json
import os
import random
import resource
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402
import local_kumo_common as kc  # noqa: E402

OUT_DIR = "out"
TUNING_JSONL = os.path.join(OUT_DIR, "local_kumo_tuning.jsonl")
N_BOOT = 1000
FOLDS = (0, 1, 2, 3, 4)
INNER_TRAIN_FOLDS = (1, 2, 3)
INNER_VAL_FOLD = 4
REF_NAMES = ("one_item", "simple", "cat4", "net", "s1", "c3")
SAVED_REF_AUC = {"one_item": 0.5188, "simple": 0.5368, "cat4": 0.643764,
                 "net": 0.646507, "s1": 0.650129, "c3": 0.653661}


def rss_mb():
    """Peak resident memory in MiB (ru_maxrss is bytes on macOS, KiB on Linux)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return round(raw / divisor, 1), int(raw)


def gpu_name(device):
    """Name of the CUDA GPU (None on the CPU or MPS)."""
    if device != "cuda":
        return None
    import torch
    return torch.cuda.get_device_name(0)


def reset_gpu_peak(device):
    """Start a new peak GPU memory measurement (CUDA only)."""
    if device == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_mb(device):
    """Peak GPU memory in MiB: allocated by torch, and reserved by the cache."""
    if device != "cuda":
        return None, None
    import torch
    divisor = 1024.0 * 1024.0
    return (round(torch.cuda.max_memory_allocated() / divisor, 1),
            round(torch.cuda.max_memory_reserved() / divisor, 1))


def build_table(X, y, ctx_idx, qry_idx, device):
    """One Kumo TableTensor: context rows first, then query rows."""
    import pandas as pd
    import sdm
    names = [f"f{j}" for j in range(X.shape[1])]
    idx = np.concatenate([ctx_idx, qry_idx])
    df = pd.DataFrame(X[idx], columns=names)
    df["target"] = y[idx].astype(int)
    table = sdm.TableTensor.from_pandas(
        df=df, stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
        device=device)
    return table[:len(ctx_idx)], table[len(ctx_idx):]


def kumo_fit_predict(context, query, size, estimators, device, seed, batch, t0):
    """Fit once on the context, then predict the query rows in batches."""
    import torch
    import sdm
    gen = None
    try:
        gen = torch.Generator(device=device).manual_seed(seed)
        t_fit = time.time()
        model = sdm.models.KumoTabular(task="classification", size=size,
                                       device=device)
        model.fit(x=context.drop_columns("target"), y=context["target"],
                  num_estimators=estimators, generator=gen)
    except Exception as exc:  # MPS may not take a device generator
        if gen is None:
            raise
        print(f"[{time.time() - t0:.0f}s] device generator failed ({exc}); "
              "retrying with a CPU generator", flush=True)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t_fit = time.time()
        model = sdm.models.KumoTabular(task="classification", size=size,
                                       device=device)
        model.fit(x=context.drop_columns("target"), y=context["target"],
                  num_estimators=estimators, generator=gen)
    fit_s = time.time() - t_fit
    print(f"[{time.time() - t0:.0f}s] fit done in {fit_s:.1f}s", flush=True)
    n_q = query.shape[0]
    preds = []
    t_pred = time.time()
    for start in range(0, n_q, batch):
        stop = min(start + batch, n_q)
        probs = model.predict(query[start:stop].drop_columns("target"))
        pdf = probs.to_pandas()
        pos_col = "1" if "1" in pdf.columns else pdf.columns[-1]
        preds.append(pdf[pos_col].to_numpy(dtype=float))
        if start == 0:
            print("prob columns:", list(pdf.columns), flush=True)
        if stop == n_q or (start // batch) % 5 == 4:
            print(f"[{time.time() - t0:.0f}s] predicted {stop}/{n_q}", flush=True)
    model.clear()
    return np.concatenate(preds), fit_s, time.time() - t_pred


def common_record(args, device, t0):
    import torch
    return {
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tag": args.tag, "mode": args.mode, "device": device,
        "gpu_name": gpu_name(device),
        "torch": torch.__version__, "size": args.size,
        "context": None, "estimators": args.estimators, "batch": args.batch,
        "features": 57, "seed": args.seed, "threads": args.threads,
    }


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print("wrote", path, flush=True)


def run_inner(args, d):
    t0 = time.time()
    device = args.device
    reset_gpu_peak(device)
    fold_of = d["fold_of"]
    train_mask = np.isin(fold_of, INNER_TRAIN_FOLDS)
    val_mask = fold_of == INNER_VAL_FOLD
    X = kc.split_features(d, train_mask)
    assert np.all(np.isfinite(X))
    shift = kc.check_features_ignore_held_out_rank(d, train_mask, ~train_mask)
    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    n_ctx = min(args.context, len(train_idx))
    ctx_idx = kc.sample_context(train_idx, n_ctx, args.seed)
    kc.check_no_test_in_context(d, ctx_idx, val_idx)
    q_ctx = len(set(d["qid_str"][ctx_idx].tolist()))
    q_all_train = len(set(d["questions"][i] for i in train_idx))
    q_val = len(set(d["qid_str"][val_idx].tolist()))
    assert q_val == len(set(d["questions"][i] for i in val_idx))
    assert q_ctx <= q_all_train
    simple_pred = kc.simple_logistic(X, d["y"], train_idx, val_idx)
    simple_auc = pb.auc(d["y"][val_idx], simple_pred)
    one_auc = pb.auc(d["y"][val_idx], d["one_item"][val_idx])
    print(f"[{time.time() - t0:.0f}s] inner split: train {len(train_idx)} rows "
          f"(folds 1-3), val {len(val_idx)} rows (fold 4); ctx {n_ctx}; "
          f"simple {simple_auc:.4f}, one-item {one_auc:.4f}", flush=True)
    context, query = build_table(X, d["y"], ctx_idx, val_idx, device)
    pred, fit_s, pred_s = kumo_fit_predict(context, query, args.size,
                                           args.estimators, device,
                                           args.seed, args.batch, t0)
    assert len(pred) == len(val_idx) and np.all(np.isfinite(pred))
    auc = pb.auc(d["y"][val_idx], pred)
    mb, raw = rss_mb()
    gpu_alloc, gpu_res = gpu_peak_mb(device)
    rec = common_record(args, device, t0)
    rec.update({
        "phase": "inner_validation", "train_folds": INNER_TRAIN_FOLDS,
        "val_fold": INNER_VAL_FOLD,
        "train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
        "context": int(n_ctx), "context_questions": int(q_ctx),
        "train_questions": int(q_all_train), "val_questions": int(q_val),
        "kumo_auc": auc,
        "simple_logistic_auc": simple_auc, "one_item_auc": one_auc,
        "context_positive_share": float(d["y"][ctx_idx].mean()),
        "val_positive_share": float(d["y"][val_idx].mean()),
        "holdout_fold0_rows_used": 0,
        "feature_shift_when_train_ranks_perturbed": shift,
        "fit_seconds": round(fit_s, 1), "predict_seconds": round(pred_s, 1),
        "elapsed_seconds": round(time.time() - t0, 1),
        "max_rss_mb": mb, "max_rss_raw": raw,
        "gpu_peak_allocated_mb": gpu_alloc,
        "gpu_peak_reserved_mb": gpu_res,
    })
    with open(TUNING_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=2), flush=True)
    return rec


def run_fold(args, d, fold):
    t0 = time.time()
    device = args.device
    reset_gpu_peak(device)
    fold_of = d["fold_of"]
    train_mask = fold_of != fold
    test_mask = fold_of == fold
    X = kc.split_features(d, train_mask)
    assert np.all(np.isfinite(X))
    shift = kc.check_features_ignore_held_out_rank(d, train_mask, test_mask)
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    n_ctx = min(args.context, len(train_idx))
    ctx_idx = kc.sample_context(train_idx, n_ctx, args.seed)
    kc.check_no_test_in_context(d, ctx_idx, test_idx)
    q_ctx = len(set(d["qid_str"][ctx_idx].tolist()))
    q_test = len(set(d["qid_str"][test_idx].tolist()))
    simple_pred = kc.simple_logistic(X, d["y"], train_idx, test_idx)
    simple_auc = pb.auc(d["y"][test_idx], simple_pred)
    one_auc = pb.auc(d["y"][test_idx], d["one_item"][test_idx])
    print(f"[{time.time() - t0:.0f}s] fold {fold}: train {len(train_idx)} rows, "
          f"test {len(test_idx)} rows ({q_test} questions); ctx {n_ctx} "
          f"({q_ctx} questions); simple {simple_auc:.4f}, one-item {one_auc:.4f}",
          flush=True)
    context, query = build_table(X, d["y"], ctx_idx, test_idx, device)
    pred, fit_s, pred_s = kumo_fit_predict(context, query, args.size,
                                           args.estimators, device,
                                           args.seed, args.batch, t0)
    assert len(pred) == len(test_idx) and np.all(np.isfinite(pred))
    auc = pb.auc(d["y"][test_idx], pred)
    mb, raw = rss_mb()
    gpu_alloc, gpu_res = gpu_peak_mb(device)
    rec = common_record(args, device, t0)
    rec.update({
        "fold": fold, "context": int(n_ctx), "query": int(len(test_idx)),
        "test_questions": int(q_test), "context_questions": int(q_ctx),
        "kumo_auc_full_fold": auc,
        "simple_logistic_auc_full_fold": simple_auc,
        "one_item_auc_full_fold": one_auc,
        "context_positive_share": float(d["y"][ctx_idx].mean()),
        "test_positive_share": float(d["y"][test_idx].mean()),
        "feature_shift_when_test_ranks_perturbed": shift,
        "fit_seconds": round(fit_s, 1), "predict_seconds": round(pred_s, 1),
        "elapsed_seconds": round(time.time() - t0, 1),
        "max_rss_mb": mb, "max_rss_raw": raw,
        "gpu_peak_allocated_mb": gpu_alloc,
        "gpu_peak_reserved_mb": gpu_res,
    })
    write_json(os.path.join(OUT_DIR, f"local_kumo_full_fold{fold}.json"), rec)
    with open(os.path.join(OUT_DIR, f"local_kumo_full_fold{fold}_pred.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "fold", "question", "y", "kumo_pred"])
        for i, p in zip(test_idx, pred):
            w.writerow([int(i), fold, "\x1f".join(d["questions"][i]),
                        int(d["y"][i]), f"{p:.8f}"])
    print(f"fold {fold}: Kumo AUC {auc:.4f}  elapsed {time.time() - t0:.0f}s",
          flush=True)
    return rec


def run_smoke(args, d):
    t0 = time.time()
    device = args.device
    reset_gpu_peak(device)
    fold_of = d["fold_of"]
    fold = args.fold
    train_mask = fold_of != fold
    test_mask = fold_of == fold
    X = kc.split_features(d, train_mask)
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    ctx_idx = kc.sample_context(train_idx, args.context, args.seed)
    rng = np.random.default_rng(args.seed + 1)
    qry_idx = np.sort(rng.choice(test_idx, size=min(args.query, len(test_idx)),
                                 replace=False))
    assert len(set(ctx_idx.tolist()) & set(qry_idx.tolist())) == 0
    context, query = build_table(X, d["y"], ctx_idx, qry_idx, device)
    pred, fit_s, pred_s = kumo_fit_predict(context, query, args.size,
                                           args.estimators, device,
                                           args.seed, args.batch, t0)
    auc = pb.auc(d["y"][qry_idx], pred)
    mb, raw = rss_mb()
    gpu_alloc, gpu_res = gpu_peak_mb(device)
    rec = common_record(args, device, t0)
    rec.update({
        "fold": fold, "context": int(len(ctx_idx)), "query": int(len(qry_idx)),
        "kumo_auc": auc,
        "simple_logistic_auc": pb.auc(d["y"][qry_idx],
                                      kc.simple_logistic(X, d["y"], train_idx, qry_idx)),
        "one_item_auc": pb.auc(d["y"][qry_idx], d["one_item"][qry_idx]),
        "fit_seconds": round(fit_s, 1), "predict_seconds": round(pred_s, 1),
        "elapsed_seconds": round(time.time() - t0, 1),
        "max_rss_mb": mb, "max_rss_raw": raw,
        "gpu_peak_allocated_mb": gpu_alloc,
        "gpu_peak_reserved_mb": gpu_res,
    })
    write_json(os.path.join(OUT_DIR, f"local_kumo_smoke_{args.tag}.json"), rec)
    print(json.dumps(rec, indent=2), flush=True)
    return rec


def bootstrap_multi(y, pred, refs, qid, n_boot=N_BOOT, seed=20261220):
    """Paired bootstrap over questions: 95% range for AUC and AUC - ref AUC."""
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
    ci = (vals[int(0.025 * (m - 1))], vals[int(0.975 * (m - 1))])
    out = {}
    for k in names:
        d = sorted(diffs[k])
        md = len(d)
        out[k] = (d[int(0.025 * (md - 1))], d[int(0.975 * (md - 1))])
    return ci, out, m


def run_combine(args, d):
    t0 = time.time()
    y = d["y"]
    qid = d["qid"]
    n = d["n"]
    fold_of = d["fold_of"]
    pred = np.full(n, np.nan)
    used = np.zeros(n, dtype=int)
    fold_aucs = {}
    fold_meta = []
    for k in FOLDS:
        path = os.path.join(OUT_DIR, f"local_kumo_full_fold{k}_pred.csv")
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        idx = np.array([int(r["row_index"]) for r in rows], dtype=int)
        p = np.array([float(r["kumo_pred"]) for r in rows], dtype=float)
        yy = np.array([int(r["y"]) for r in rows], dtype=int)
        assert len(idx) == int((fold_of == k).sum())
        assert np.all(fold_of[idx] == k)
        assert np.array_equal(yy, y[idx].astype(int))
        pred[idx] = p
        used[idx] += 1
        fold_aucs[k] = pb.auc(y[idx], p)
        with open(os.path.join(OUT_DIR, f"local_kumo_full_fold{k}.json"),
                  encoding="utf-8") as f:
            fold_meta.append(json.load(f))
    assert np.all(used == 1), "every row must be scored in exactly one fold"
    assert np.all(np.isfinite(pred))
    pooled = pb.auc(y, pred)

    refs = {}
    ref_path = os.path.join(OUT_DIR, "local_refs_oof.csv")
    ref_cols = []
    if os.path.exists(ref_path):
        with open(ref_path, newline="", encoding="utf-8") as f:
            rrows = list(csv.DictReader(f))
        assert len(rrows) == n
        ri = np.array([int(r["row_index"]) for r in rrows], dtype=int)
        assert np.array_equal(ri, np.arange(n))
        ry = np.array([int(r["y"]) for r in rrows], dtype=int)
        assert np.array_equal(ry, y.astype(int))
        ref_cols = [c for c in rrows[0]
                    if c not in ("row_index", "fold", "question", "y")]
        for c in ref_cols:
            refs[c] = np.array([float(r[c]) for r in rrows], dtype=float)

    ref_auc = {c: pb.auc(y, refs[c]) for c in refs}
    ref_fold = {c: {k: pb.auc(y[fold_of == k], refs[c][fold_of == k])
                    for k in FOLDS} for c in refs}
    # Check the reference predictions reproduce the saved Round 7/6 numbers.
    ref_checks = []
    for c in refs:
        if c in SAVED_REF_AUC:
            diff = abs(ref_auc[c] - SAVED_REF_AUC[c])
            ref_checks.append((c, ref_auc[c], SAVED_REF_AUC[c], diff))
            assert diff < 5e-5, (c, ref_auc[c], SAVED_REF_AUC[c])

    ci, diffs, n_ok = (None, {}, 0)
    if refs:
        ci, diffs, n_ok = bootstrap_multi(y, pred, refs, qid)

    unseen = [k for k in FOLDS if k != INNER_VAL_FOLD]
    pooled_unseen = pb.auc(y[np.isin(fold_of, unseen)], pred[np.isin(fold_of, unseen)])

    meta = fold_meta[0]
    lines = [
        "Local Kumo Tabular test on the OpAQ top-third task - pooled results",
        f"model: NVIDIA Kumo Tabular (structured-data-models {args.sdm_version}, "
        f"torch {meta['torch']}), task=classification, single table",
        f"device: {meta['device']}  (CUDA available: {args.cuda_available}; "
        f"MPS available: {args.mps_available})",
        f"machine: {args.host}",
        f"setting (fixed before the 5 outer folds were scored): size={meta['size']}, "
        f"estimators={meta['estimators']}, context={meta['context']} rows "
        f"(sampled from the 4 training folds, seed {meta['seed']}), batch={meta['batch']}",
        f"rows: {n:,} person-question rows, {len(set(qid))} questions, "
        "5 folds by question (seed 20261220) - same as Round 8",
        "features: same 57 columns as S1, built inside each fold from the 4",
        "training folds only; the held-out fold's ranks are never used",
        "(checked: max feature shift when held-out ranks are replaced = 0).",
        "",
        "Per-fold AUC (all rows of each held-out fold scored):",
        ("  fold   rows   questions   Kumo AUC   "
         + "   ".join(f"{c:>8}" for c in refs) if refs else
         "  fold   rows   questions   Kumo AUC   simple   one_item"),
    ]
    for j, k in enumerate(FOLDS):
        m = fold_meta[j]
        line = (f"  {k:>4} {m['query']:>6} {m['test_questions']:>10}   "
                f"{fold_aucs[k]:>8.4f}")
        if refs:
            line += "   " + "   ".join(f"{ref_fold[c][k]:>8.4f}" for c in refs)
        else:
            line += (f"   {m['simple_logistic_auc_full_fold']:>6.4f}   "
                     f"{m['one_item_auc_full_fold']:>7.4f}")
        lines.append(line)
    lines += [
        "",
        f"Pooled AUC over all {n:,} rows: Kumo {pooled:.6f}"
        + (f"  95% range [{ci[0]:.3f}, {ci[1]:.3f}] ({n_ok} bootstrap resamples over questions)"
           if ci else ""),
        f"Pooled AUC over the 4 folds 0-3 (not seen in tuning; fold 4 was the "
        f"inner validation fold): {pooled_unseen:.6f}",
    ]
    if refs:
        lines += ["", "Reference models (same rows, features and folds; from out/local_refs_oof.csv):"]
        for c in refs:
            lines.append(f"  {c:<8} pooled {ref_auc[c]:.6f}   folds "
                         + " ".join(f"{ref_fold[c][k]:.4f}" for k in FOLDS))
        lines += [
            "",
            "Paired question bootstrap (1,000 resamples over questions; same draws for all):",
            "  comparison                      gap      95% range        verdict",
        ]
        for c in refs:
            lo, hi = diffs[c]
            gap = pooled - ref_auc[c]
            if lo > 0.0:
                verdict = "Kumo clearly higher"
            elif hi < 0.0:
                verdict = "reference clearly higher"
            else:
                verdict = "not clearly different"
            lines.append(f"  Kumo - {c:<22} {gap:>+8.4f}  [{lo:+.3f}, {hi:+.3f}]   {verdict}")
        rule = []
        if "simple" in refs and "one_item" in refs:
            ok = pooled > ref_auc["simple"] + 1e-12 and diffs["one_item"][0] > 0.0
            rule.append("vs the simple logistic model: "
                        + ("PASSES" if ok else "does not pass")
                        + f" (AUC {pooled:.6f} vs {ref_auc['simple']:.6f}; paired range "
                        f"vs one earlier answer [{diffs['one_item'][0]:+.3f}, "
                        f"{diffs['one_item'][1]:+.3f}])")
        for c, label in (("cat4", "CatBoost, depth 4 (.644)"),
                         ("s1", "S1 (.650)"), ("c3", "C3 (.654)")):
            if c not in refs:
                continue
            lo, hi = diffs[c]
            if lo > 0.0:
                res = "Kumo is clearly higher (passes the rule)"
            elif hi < 0.0:
                res = f"{c} is clearly higher"
            else:
                res = "not clearly different"
            rule.append(f"vs {label}: {res} (gap {pooled - ref_auc[c]:+.4f} "
                        f"[{lo:+.3f}, {hi:+.3f}])")
        lines += [
            "",
            "Honest rule (same as earlier rounds):",
            "  vs the simple logistic model: Kumo passes only if its AUC is higher",
            "  than the simple model's and the paired 95% range for",
            "  AUC(Kumo) - AUC(one earlier answer) lies fully above 0.",
            "  vs another model: Kumo is clearly better only if its AUC is higher and",
            "  the paired 95% range for the gap lies fully above 0; if the range lies",
            "  fully below 0, the other model is clearly better; else not clearly different.",
            "  Results:",
        ] + ["    " + r for r in rule]
        # the reference OOF checks
        lines += ["", "Reference OOF checks vs saved Round 6-8 values:"]
        for c, a, sv, diff in ref_checks:
            lines.append(f"  {c:<8} recomputed {a:.6f}  saved {sv:.6f}  diff {diff:.1e}")
    else:
        lines += ["", "Reference predictions out/local_refs_oof.csv not found: no paired gaps."]
    lines += ["", "Tuning history: see out/local_kumo_tuning.jsonl (inner validation on fold 4 only)."]
    text = "\n".join(lines) + "\n"
    out_path = os.path.join(OUT_DIR, "local_kumo_full_summary.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(OUT_DIR, "local_kumo_full_oof.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "fold", "question", "y", "kumo_pred"])
        for i in range(n):
            w.writerow([i, int(fold_of[i]), "\x1f".join(d["questions"][i]),
                        int(y[i]), f"{pred[i]:.8f}"])
    print(text)
    print("wrote", out_path, f"({time.time() - t0:.0f}s)")
    return pooled, fold_aucs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("inner", "final", "smoke", "combine"),
                    required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--size", default="small")
    ap.add_argument("--context", type=int, default=2000)
    ap.add_argument("--query", type=int, default=200)
    ap.add_argument("--estimators", type=int, default=2)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import torch
    import sdm
    args.sdm_version = getattr(sdm, "__version__", "?")
    args.cuda_available = bool(torch.cuda.is_available())
    args.mps_available = bool(getattr(torch.backends, "mps", None)
                              and torch.backends.mps.is_available())
    import platform
    args.host = (f"{platform.system()} {platform.release()} {platform.machine()}, "
                 f"{os.cpu_count()} logical CPUs, Python {platform.python_version()}")
    if args.device == "cuda":
        assert torch.cuda.is_available(), "CUDA is not available on this machine"
        torch.cuda.init()
    elif args.device == "mps":
        assert args.mps_available, "MPS is not available on this machine"
    assert args.device in ("cpu", "cuda", "mps")
    torch.set_num_threads(args.threads)
    if args.device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    print(f"device={args.device} torch={torch.__version__} sdm={args.sdm_version} "
          f"cuda={args.cuda_available} mps={args.mps_available} "
          f"threads={args.threads} mode={args.mode}", flush=True)

    d = kc.load_all("score")
    print(f"data: {d['n']:,} rows, {len(set(d['questions']))} questions, "
          f"{int(d['y'].sum()):,} top-third rows", flush=True)
    if args.mode == "combine":
        run_combine(args, d)
    elif args.mode == "smoke":
        run_smoke(args, d)
    elif args.mode == "inner":
        run_inner(args, d)
    else:
        folds = FOLDS if args.fold < 0 else (args.fold,)
        for k in folds:
            run_fold(args, d, k)


if __name__ == "__main__":
    main()
