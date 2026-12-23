#!/usr/bin/env python3
"""Score an ENTIRE held-out question fold with Kumo Tabular (CPU).

Same bounded setup as kumo_test.py: small model, 2,000-row context drawn from
the 4 training folds, 57 S1 features built from training rows only, fold 0
question split. Context is fitted once, then query rows are predicted in
batches so the full 12,183-row fold can be scored on a CPU with 3.8 GB RAM.

Writes out/kumo_fold0.json and out/kumo_fold0_pred.csv.
"""
import argparse
import csv
import json
import os
import random
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

SEED = 20261220


def split_features(d, train_mask):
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
    return np.column_stack([d["Xb"], other_mean, other_count, other_missing])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--context", type=int, default=2000)
    ap.add_argument("--estimators", type=int, default=2)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--size", default="small")
    ap.add_argument("--tag", default="fold0")
    args = ap.parse_args()

    t0 = time.time()
    cells, y, qid, _folds = mr.make_folds()
    rows = pb.load_rows("out/opaq_clean.csv")
    cells2 = pb.build_cells(rows)
    assert len(cells2) == len(cells) == 60_343
    y2, rank = pb.top_third(cells2, "score")
    assert np.array_equal(y, y2)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng0 = random.Random(pb.SEED)
    rng0.shuffle(qs)
    fold_of_question = {q: i % pb.N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    Xb = pb.base_matrix(cells)
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)
    d = {"rank": rank, "by_person": by_person, "n": len(cells), "Xb": Xb}
    train_mask = fold_of != args.fold
    test_mask = fold_of == args.fold
    X = split_features(d, train_mask)
    n_features = X.shape[1]
    one_item = np.full(len(cells), 0.5)
    _om, _oc, _omiss, oi = pb.other_features(rank, by_person, questions,
                                            fold_of, args.fold)
    one_item[test_mask] = oi[test_mask]

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    rng = np.random.default_rng(args.seed)
    n_ctx = min(args.context, len(train_idx))
    ctx_idx = np.sort(rng.choice(train_idx, size=n_ctx, replace=False))

    # Same simple logistic baseline, fitted on all 4 training folds and scored
    # on the full held-out fold.
    mu = X[train_idx].mean(axis=0)
    sd = X[train_idx].std(axis=0)
    keep = sd > 1e-12
    Xtr = np.zeros_like(X[train_idx])
    Xte = np.zeros_like(X[test_idx])
    Xtr[:, keep] = (X[train_idx][:, keep] - mu[keep]) / sd[keep]
    Xte[:, keep] = (X[test_idx][:, keep] - mu[keep]) / sd[keep]
    w = pb.fit_logistic(Xtr, y[train_idx], lam=1.0)
    simple_pred = pb.predict(Xte, w)
    simple_auc = pb.auc(y[test_idx], simple_pred)
    one_auc = pb.auc(y[test_idx], one_item[test_idx])
    # Context-only simple baseline (same 2,000 rows Kumo reads)
    mu_c = X[ctx_idx].mean(axis=0)
    sd_c = X[ctx_idx].std(axis=0)
    keep_c = sd_c > 1e-12
    Xc = np.zeros_like(X[ctx_idx])
    Xte_c = np.zeros_like(X[test_idx])
    Xc[:, keep_c] = (X[ctx_idx][:, keep_c] - mu_c[keep_c]) / sd_c[keep_c]
    Xte_c[:, keep_c] = (X[test_idx][:, keep_c] - mu_c[keep_c]) / sd_c[keep_c]
    w_c = pb.fit_logistic(Xc, y[ctx_idx], lam=1.0)
    simple_ctx_auc = pb.auc(y[test_idx], pb.predict(Xte_c, w_c))
    print(f"[{time.time()-t0:.0f}s] data ready: ctx {n_ctx}, test {len(test_idx)}, "
          f"features {n_features}; full-fold simple AUC {simple_auc:.4f}, "
          f"simple-on-context AUC {simple_ctx_auc:.4f}, one-item AUC {one_auc:.4f}",
          flush=True)

    import pandas as pd
    import torch
    import sdm

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = [f"f{j}" for j in range(n_features)]
    all_idx = np.concatenate([ctx_idx, test_idx])
    df = pd.DataFrame(X[all_idx], columns=names)
    df["target"] = y[all_idx].astype(int)
    table = sdm.TableTensor.from_pandas(
        df=df, stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
        device=device)
    context, query = table[:n_ctx], table[n_ctx:]
    model = sdm.models.KumoTabular(task="classification", size=args.size,
                                   device=device)
    print(f"[{time.time()-t0:.0f}s] model loaded on {device}", flush=True)
    model.fit(x=context.drop_columns("target"), y=context["target"],
              num_estimators=args.estimators,
              generator=torch.Generator(device=device).manual_seed(args.seed))
    print(f"[{time.time()-t0:.0f}s] context fitted; predicting "
          f"{len(test_idx)} rows in batches of {args.batch}", flush=True)
    preds = []
    n = len(test_idx)
    for start in range(0, n, args.batch):
        stop = min(start + args.batch, n)
        batch = query[start:stop].drop_columns("target")
        probs = model.predict(batch)
        pdf = probs.to_pandas()
        pos_col = "1" if "1" in pdf.columns else pdf.columns[-1]
        preds.append(pdf[pos_col].to_numpy(dtype=float))
        if start == 0:
            print("prob columns:", list(pdf.columns), flush=True)
        print(f"[{time.time()-t0:.0f}s] predicted {stop}/{n}", flush=True)
    model.clear()
    pred = np.concatenate(preds)
    assert len(pred) == len(test_idx)
    kumo_auc = pb.auc(y[test_idx], pred)
    acc = float(((pred >= 0.5).astype(int) == y[test_idx]).mean())
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = {
        "fold": args.fold, "seed": args.seed, "size": args.size,
        "context": n_ctx, "query": int(len(test_idx)),
        "estimators": args.estimators, "batch": args.batch,
        "features": n_features,
        "kumo_auc_full_fold": kumo_auc, "kumo_accuracy_full_fold": acc,
        "simple_auc_full_fold": simple_auc,
        "simple_context_auc_full_fold": simple_ctx_auc,
        "one_item_auc_full_fold": one_auc,
        "context_positive_share": float(y[ctx_idx].mean()),
        "query_positive_share": float(y[test_idx].mean()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "max_rss_mb": round(rss_mb, 1),
    }
    path = f"out/kumo_{args.tag}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(f"out/kumo_{args.tag}_pred.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index", "question", "y", "kumo_pred", "simple_pred"])
        for i, p in zip(test_idx, pred):
            writer.writerow([int(i), "\x1f".join(questions[i]), int(y[i]),
                             f"{p:.8f}", ""])
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
