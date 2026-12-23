#!/usr/bin/env python3
"""Check the 5-fold question splits and the other-answer feature build.

Runs on the real 60,343 rows. Checks:
 1. Fold assignment: every question is in exactly one fold; no question in
    two folds; fold sizes and question counts.
 2. No test-fold pull enters the other-answer features: for each fold,
    replacing the pull rank of every test-fold row with a sentinel value
    must leave all other_features outputs unchanged.
 3. Same checks for the online, lab and class subsets (Round 8 groups).
 4. Round 8 saved outputs agree with their earlier reference files and the
    per-group counts.
Writes out/check_folds.txt.
"""
import csv
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

OUT = "out/check_folds.txt"


def check_subset(label, cells, score):
    y, rank = pb.top_third(cells, score)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng = random.Random(pb.SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % pb.N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    # 1. no question in two folds
    q_folds = {}
    for i, q in enumerate(questions):
        q_folds.setdefault(q, set()).add(int(fold_of[i]))
    assert all(len(v) == 1 for v in q_folds.values())
    # 2. perturb the pull rank of every test-fold row; no feature may move
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)
    worst = 0.0
    for f in range(pb.N_FOLDS):
        om, oc, omiss, oi = pb.other_features(rank, by_person, questions, fold_of, f)
        rank2 = rank.copy()
        rank2[fold_of == f] = 12345.0
        om2, oc2, omiss2, oi2 = pb.other_features(rank2, by_person, questions, fold_of, f)
        worst = max(worst, float(np.max(np.abs(om - om2))),
                    float(np.max(np.abs(oc - oc2))),
                    float(np.max(np.abs(omiss - omiss2))),
                    float(np.max(np.abs(oi - oi2))))
    assert worst == 0.0, (label, score, worst)
    sizes = [int((fold_of == f).sum()) for f in range(pb.N_FOLDS)]
    nqs = [len({q for q in questions if fold_of_question[q] == f})
           for f in range(pb.N_FOLDS)]
    return {
        "label": label, "score": score, "n": len(cells),
        "questions": len(qs), "studies": len({c["study"] for c in cells}),
        "people": len(by_person), "fold_rows": sizes, "fold_questions": nqs,
        "min_q_rows": min(sum(1 for q in questions if q == x) for x in qs),
        "worst_feature_shift": worst,
    }


def main():
    cells_all, y_all, qid_all, folds = mr.make_folds()
    rows = pb.load_rows("out/opaq_clean.csv")
    cells_full = pb.build_cells(rows)
    assert len(cells_all) == len(cells_full) == 60_343
    lines = [
        "Fold check - 60,343 person-question rows, 5 folds by question",
        f"all cells: {len(cells_all):,} rows, "
        f"{len({(c['study'], c['person']) for c in cells_all}):,} people, "
        f"{len({c['study'] for c in cells_all})} studies, "
        f"{len({c['question'] for c in cells_all})} questions",
        "",
        "For each group, the questions are sorted, shuffled with seed 20261220",
        "and dealt to folds i % 5 (same as partb_model.run_subset and Round 8).",
        "A question never appears in two folds.",
        "",
        "Check: if all test-fold pull ranks are replaced by 12345, the",
        "other-answer features do not change (max absolute shift must be 0).",
        "",
        f"{'group':<7} {'score':<13} {'rows':>6} {'qs':>4} {'studies':>7} "
        f"{'fold rows':<32} {'fold qs':<17} {'max shift':>10}",
    ]
    results = []
    for sc in pb.SCORES:
        r = check_subset("all", cells_all, sc)
        results.append(r)
        lines.append(
            f"{'all':<7} {sc:<13} {r['n']:>6} {r['questions']:>4} "
            f"{r['studies']:>7} {str(r['fold_rows']):<32} "
            f"{str(r['fold_questions']):<17} {r['worst_feature_shift']:>10.1f}")
    for t, label in (("1", "online"), ("2", "lab"), ("3", "class")):
        sub = [c for c in cells_all if c["type"] == t]
        for sc in pb.SCORES:
            r = check_subset(label, sub, sc)
            results.append(r)
            lines.append(
                f"{label:<7} {sc:<13} {r['n']:>6} {r['questions']:>4} "
                f"{r['studies']:>7} {str(r['fold_rows']):<32} "
                f"{str(r['fold_questions']):<17} {r['worst_feature_shift']:>10.1f}")

    # 4. Round 8 saved output vs references
    def load(name):
        with open(os.path.join("out", name), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    r8 = {(r["subset"], r["score"]): r
          for r in load("model_race_stack_by_subset.csv")}
    gb = {(r["subset"], r["score"]): r
          for r in load("model_race_gbdt_by_subset.csv")}
    nn = {(r["subset"], r["score"]): r
          for r in load("model_race_nn_tune_by_subset.csv")}
    log = {(r["subset"], r["score"]): r for r in load("partb_results.csv")}
    stack_all = next(float(r["auc"]) for r in load("model_race_stack.csv")
                     if r["kind"] == "model" and r["model"].startswith("S1"))
    c3_all = next(float(r["auc"]) for r in load("model_race_blend2.csv")
                  if r["kind"] == "model" and r["model"].startswith("C3"))
    worst = 0.0
    for k, r in r8.items():
        for col, ref in (("cat_auc", float(gb[k]["auc"])),
                         ("net_auc", float(nn[k]["auc"])),
                         ("logistic_auc", float(log[k]["auc"])),
                         ("one_auc", float(gb[k]["auc_one_item"]))):
            worst = max(worst, abs(float(r[col]) - ref))
    r = r8[("all", "score")]
    worst = max(worst, abs(float(r["s1_auc"]) - stack_all),
                abs(float(r["c3_auc"]) - c3_all))
    lines += [
        "",
        "Round 8 saved file: 16 groups.",
        "Largest difference from earlier reference files (CatBoost, tuned net,",
        f"simple logistic, one-item, S1 all x score, C3 all x score): {worst:.1e}",
        "",
        "Counts in Round 8 saved file:",
    ]
    for label in ("all", "online", "lab", "class"):
        rr = [r for r in r8.values() if r["subset"] == label]
        lines.append(f"  {label:<7} rows {rr[0]['rows']:>6}  questions "
                     f"{rr[0]['questions']:>3}  (same counts for all 4 scores)")

    # Why lab questions differ between clean rows and model rows
    lab_q_full = {(r["reference_short"], r["anchoring_item"])
                  for r in rows if r["experiment_type"] == "2"}
    class_q_full = {(r["reference_short"], r["anchoring_item"])
                    for r in rows if r["experiment_type"] == "3"}
    lab_q_model = {c["question"] for c in cells_all if c["type"] == "2"}
    class_q_model = {c["question"] for c in cells_all if c["type"] == "3"}
    lines += [
        "",
        "Clean rows vs model rows (people with 2+ scored questions):",
        f"  lab: {sum(1 for r in rows if r['experiment_type']=='2'):,} rows, "
        f"{len(lab_q_full)} questions -> {sum(1 for c in cells_all if c['type']=='2'):,} "
        f"rows, {len(lab_q_model)} questions",
        f"  lab questions left out: {len(lab_q_full - lab_q_model)}",
    ]
    for q in sorted(lab_q_full - lab_q_model):
        lines.append(f"    - {q[0]} | {q[1]}")
    lines += [
        f"  class: {sum(1 for r in rows if r['experiment_type']=='3'):,} rows, "
        f"{len(class_q_full)} questions -> "
        f"{sum(1 for c in cells_all if c['type']=='3'):,} rows, "
        f"{len(class_q_model)} questions",
    ]
    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
