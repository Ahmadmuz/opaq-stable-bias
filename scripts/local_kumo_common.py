#!/usr/bin/env python3
"""Shared data and feature code for the local Kumo Tabular checks.

Same 60,343 person-question rows, score-column top-third label, 57 features
and 5 folds by question (seed 20261220) as Round 8. Used by
scripts/local_kumo_run.py and scripts/local_refs_oof.py. Needs numpy only
(plus partb_model/model_race), so it also runs in the Kumo venv.
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

SEED = 20261220


def load_all(score="score"):
    """Rows, labels, folds, base features and one-item baseline (same as Round 8)."""
    cells, y, qid, folds = mr.make_folds()
    rows = pb.load_rows("out/opaq_clean.csv")
    cells2 = pb.build_cells(rows)
    assert len(cells2) == len(cells) == 60_343
    y2, rank = pb.top_third(cells2, score)
    assert np.array_equal(y, y2)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng0 = random.Random(pb.SEED)
    rng0.shuffle(qs)
    fold_of_question = {q: i % pb.N_FOLDS for i, q in enumerate(qs)}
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
    return {
        "cells": cells, "y": y, "qid": qid, "folds": folds, "fold_of": fold_of,
        "rank": rank, "Xb": Xb, "by_person": by_person,
        "questions": questions,
        "qid_str": np.array([q[0] + "\x1f" + q[1] for q in questions]),
        "one_item": one_item, "n": len(y), "score": score,
    }


def split_features(d, train_mask):
    """The 57 features for one split, built from its training rows only.

    A training row leaves out its own question. A held-out row uses all of
    the person's training rows. Same code as model_race_stack.split_features.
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
    assert X.shape[1] == 57, X.shape
    return X


def sample_context(train_idx, n_ctx, seed=SEED):
    """n_ctx training rows at random, in row order (same draw as kumo_fold_eval)."""
    n_ctx = min(int(n_ctx), len(train_idx))
    rng = np.random.default_rng(seed)
    ctx = np.sort(rng.choice(train_idx, size=n_ctx, replace=False))
    return ctx


def check_no_test_in_context(d, ctx_idx, test_idx):
    """Assert that context rows and query rows share no question and no row."""
    q = d["qid_str"]
    shared_q = set(q[ctx_idx].tolist()) & set(q[test_idx].tolist())
    assert not shared_q, list(shared_q)[:3]
    assert len(set(ctx_idx.tolist()) & set(test_idx.tolist())) == 0


def check_features_ignore_held_out_rank(d, train_mask, held_mask):
    """Replace held-out pull ranks with a sentinel; features must not move."""
    rank2 = d["rank"].copy()
    rank2[held_mask] = 12345.0
    d2 = dict(d, rank=rank2)
    X = split_features(d, train_mask)
    X2 = split_features(d2, train_mask)
    shift = float(np.max(np.abs(X - X2)))
    assert shift == 0.0, shift
    return shift


def simple_logistic(X, y, train_idx, test_idx):
    """Simple logistic model (ridge 1.0) on the same 57 features."""
    sXtr, sXte = mr.std_fit(X[train_idx], X[test_idx])
    w = pb.fit_logistic(sXtr, y[train_idx], lam=1.0)
    return pb.predict(sXte, w)
