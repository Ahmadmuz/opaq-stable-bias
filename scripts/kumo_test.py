#!/usr/bin/env python3
"""Try NVIDIA Kumo Tabular on the OpAQ top-third task (CPU test).

This is a bounded feasibility test, not a full rerun of S1:
  * same 60,343 person-question rows, score-column top-third label;
  * same 5-fold question split as Round 8 (seed 20261220);
  * context rows come from the 4 training folds, query rows from the held-out
    fold (no question appears in both);
  * features are the same 57 columns as S1, built from training rows only;
  * on CPU, full 4-fold context is too large, so the context and query are
    random samples of fixed size (set by command line).

Run from the project root with the Kumo environment:
    HF_HOME=/tmp/hf_kumo /tmp/kumo_env/bin/python scripts/kumo_test.py \
        --fold 0 --context 1000 --query 500 --estimators 2

Writes out/kumo_test_<fold>_<context>_<query>_<estimators>.json
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

SEED = 20261220


def split_features(d, train_mask):
    """Same feature build as model_race_stack.split_features."""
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
    ap.add_argument("--context", type=int, default=1000)
    ap.add_argument("--query", type=int, default=500)
    ap.add_argument("--estimators", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--size", default="small")
    ap.add_argument("--tag", default="")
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
    rng0 = __import__("random").Random(pb.SEED)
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
    # The one-item baseline for held-out fold rows uses training-fold rows only.
    om, oc, omiss, oi = pb.other_features(rank, by_person, questions, fold_of, args.fold)
    one_item[test_mask] = oi[test_mask]

    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]
    rng = np.random.default_rng(args.seed)
    n_ctx = min(args.context, len(train_idx))
    n_qry = min(args.query, len(test_idx))
    ctx_idx = np.sort(rng.choice(train_idx, size=n_ctx, replace=False))
    qry_idx = np.sort(rng.choice(test_idx, size=n_qry, replace=False))

    # Same simple logistic baseline, fitted on the SAME context rows.
    mu = X[ctx_idx].mean(axis=0)
    sd = X[ctx_idx].std(axis=0)
    keep = sd > 1e-12
    Xs_ctx = np.zeros_like(X[ctx_idx])
    Xs_qry = np.zeros_like(X[qry_idx])
    Xs_ctx[:, keep] = (X[ctx_idx][:, keep] - mu[keep]) / sd[keep]
    Xs_qry[:, keep] = (X[qry_idx][:, keep] - mu[keep]) / sd[keep]
    w = pb.fit_logistic(Xs_ctx, y[ctx_idx], lam=1.0)
    simple_pred = pb.predict(Xs_qry, w)
    simple_auc = pb.auc(y[qry_idx], simple_pred)
    one_auc = pb.auc(y[qry_idx], one_item[qry_idx])

    # Also simple logistic on all 4 training folds (no sampling), for reference.
    mu_all = X[train_mask].mean(axis=0)
    sd_all = X[train_mask].std(axis=0)
    keep_all = sd_all > 1e-12
    Xtr_all = np.zeros_like(X[train_mask])
    Xte_all = np.zeros_like(X[qry_idx])
    Xtr_all[:, keep_all] = (X[train_mask][:, keep_all] - mu_all[keep_all]) / sd_all[keep_all]
    Xte_all[:, keep_all] = (X[qry_idx][:, keep_all] - mu_all[keep_all]) / sd_all[keep_all]
    w_all = pb.fit_logistic(Xtr_all, y[train_mask], lam=1.0)
    simple_full_auc = pb.auc(y[qry_idx], pb.predict(Xte_all, w_all))
    print(f"[{time.time()-t0:.0f}s] data ready: ctx {n_ctx}, query {n_qry}, "
          f"features {n_features}, fold {args.fold} "
          f"(full fold {len(test_idx)} rows), simple-context AUC {simple_auc:.3f}, "
          f"simple-full AUC {simple_full_auc:.3f}, one-item AUC {one_auc:.3f}",
          flush=True)

    import pandas as pd
    import torch
    import sdm
    from sdm.evaluation import to_class_indices

    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = [f"f{j}" for j in range(n_features)]
    df = pd.DataFrame(X[np.concatenate([ctx_idx, qry_idx])], columns=names)
    df["target"] = y[np.concatenate([ctx_idx, qry_idx])].astype(int)
    # Convert once so category codes match across context and query.
    table = sdm.TableTensor.from_pandas(
        df=df,
        stypes=sdm.infer_stypes(df, overrides={"target": "categorical"}),
        device=device,
    )
    context, query = table[:n_ctx], table[n_ctx:]
    model = sdm.models.KumoTabular(task="classification", size=args.size,
                                   device=device)
    print(f"[{time.time()-t0:.0f}s] model loaded on {device}", flush=True)
    probs = model(
        x_context=context.drop_columns("target"),
        y_context=context["target"],
        x_query=query.drop_columns("target"),
        num_estimators=args.estimators,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    )
    print(f"[{time.time()-t0:.0f}s] prediction done", flush=True)
    pdf = probs.to_pandas()
    print("prob columns:", list(pdf.columns), flush=True)
    pos_col = "1" if "1" in pdf.columns else pdf.columns[-1]
    pred = pdf[pos_col].to_numpy(dtype=float)
    kumo_auc = pb.auc(y[qry_idx], pred)
    acc = float(((pred >= 0.5).astype(int) == y[qry_idx]).mean())
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out = {
        "fold": args.fold, "seed": args.seed, "size": args.size,
        "context": n_ctx, "query": n_qry, "estimators": args.estimators,
        "features": n_features, "full_fold_rows": int(len(test_idx)),
        "kumo_auc": kumo_auc, "kumo_accuracy": acc,
        "simple_context_auc": simple_auc,
        "simple_full_context_auc": simple_full_auc,
        "one_item_auc": one_auc,
        "context_positive_share": float(y[ctx_idx].mean()),
        "query_positive_share": float(y[qry_idx].mean()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "max_rss_mb": round(rss_mb, 1),
    }
    tag = args.tag or f"{args.fold}_{n_ctx}_{n_qry}_{args.estimators}"
    path = f"out/kumo_test_{tag}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
