#!/usr/bin/env python3
"""Compare a fresh Round 8 re-run with the saved Round 8 results.

Reads the saved (old) CSV from out/local_backup/model_race_stack_by_subset.csv
and the new CSV from out/local_model_race_stack_by_subset.csv, matches the 16
groups on (subset, score), and writes out/local_round8_compare.txt.

Run from the project root:
    python3 scripts/local_compare_round8.py
"""
import csv
import os

OLD = "out/local_backup/model_race_stack_by_subset.csv"
NEW = "out/local_model_race_stack_by_subset.csv"
OUT = "out/local_round8_compare.txt"
FLAGS = ("s1_passes_simple", "s1_passes_cat", "cat_beats_s1", "s1_passes_net",
         "net_beats_s1", "s1_passes_c3", "c3_beats_s1", "c3_passes_simple",
         "c3_passes_cat", "cat_beats_c3", "c3_passes_net", "net_beats_c3")
TEXT = ("subset", "score", "s1_w_cat_folds", "s1_w_net_folds",
        "fold_aucs_s1", "fold_aucs_c3")
EPS = 1e-9


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["subset"], r["score"]): r for r in csv.DictReader(f)}


def main():
    old, new = load(OLD), load(NEW)
    lines = [
        "Round 8 re-run compared with the saved results",
        f"old: {OLD}",
        f"new: {NEW}",
        "",
    ]
    assert set(old) == set(new), (set(old) ^ set(new))
    lines.append(f"groups: {len(old)} (both files), keys match: yes")
    num_cols = [c for c in old[("all", "score")] if c not in FLAGS + TEXT]
    worst = {c: (0.0, None, None, None) for c in num_cols}
    text_diff = {c: [] for c in TEXT}
    flag_diff = []
    for key in sorted(old):
        o, n = old[key], new[key]
        for c in num_cols:
            try:
                d = abs(float(o[c]) - float(n[c]))
            except ValueError:
                if o[c] != n[c]:
                    text_diff.setdefault(c, []).append((key, o[c], n[c]))
                continue
            if d > worst[c][0]:
                worst[c] = (d, key, o[c], n[c])
        for c in TEXT:
            if o[c] != n[c]:
                text_diff[c].append((key, o[c], n[c]))
        for c in FLAGS:
            if o[c] != n[c]:
                flag_diff.append((key, c, o[c], n[c]))

    lines.append("Largest absolute numeric difference per column (old vs new):")
    big = []
    for c in num_cols:
        d, key, a, b = worst[c]
        lines.append(f"  {c:<16} {d:.3e}" + (f"  at {key}: old {a} new {b}" if d > EPS else ""))
        if d > 1e-6:
            big.append((c, d))
    lines.append("")
    lines.append(f"Columns with max diff > 1e-6: {len(big)}" + (f" {big}" if big else ""))
    lines.append("")
    lines.append("Text columns (weights per fold, fold AUC lists):")
    for c in TEXT:
        if c in ("subset", "score"):
            continue
        lines.append(f"  {c}: {len(text_diff[c])} of 16 groups differ")
        for key, a, b in text_diff[c][:16]:
            lines.append(f"    {key}: old [{a}] new [{b}]")
    lines.append("")
    lines.append(f"Rule-flag differences: {len(flag_diff)}")
    for key, c, a, b in flag_diff:
        lines.append(f"  {key}: {c} old {a} new {b}")
    lines.append("")

    # Counts in the new file
    def count(rows, col, sub=None, score=None, val="yes"):
        return sum(1 for (s, sc), r in rows.items()
                   if (sub is None or s == sub) and (score is None or sc == score)
                   and r[col] == val)

    lines.append("Rule counts in the NEW file (and OLD file in brackets):")
    for label, col in (("S1 passes vs simple", "s1_passes_simple"),
                       ("S1 beats CatBoost depth 4", "s1_passes_cat"),
                       ("CatBoost depth 4 beats S1", "cat_beats_s1"),
                       ("S1 beats tuned net", "s1_passes_net"),
                       ("tuned net beats S1", "net_beats_s1"),
                       ("S1 beats C3", "s1_passes_c3"),
                       ("C3 beats S1", "c3_beats_s1"),
                       ("C3 passes vs simple", "c3_passes_simple"),
                       ("C3 beats CatBoost depth 4", "c3_passes_cat"),
                       ("CatBoost depth 4 beats C3", "cat_beats_c3"),
                       ("C3 beats tuned net", "c3_passes_net"),
                       ("tuned net beats C3", "net_beats_c3")):
        lines.append(f"  {label:<28} new {count(new, col):>2}/16   old {count(old, col):>2}/16")
    lines.append("  S1 passes vs simple by subset (new): "
                 + ", ".join(f"{s} {count(new, 's1_passes_simple', sub=s)}/4"
                             for s in ("all", "online", "lab", "class")))
    lines.append("  C3 passes vs simple by subset (new): "
                 + ", ".join(f"{s} {count(new, 'c3_passes_simple', sub=s)}/4"
                             for s in ("all", "online", "lab", "class")))
    lines.append("")
    lines.append("Per-group key numbers, old -> new:")
    for key in sorted(old):
        o, n = old[key], new[key]
        lines.append(
            f"  {key[0]:<7} {key[1]:<13} S1 {float(o['s1_auc']):.6f}->{float(n['s1_auc']):.6f}"
            f"  C3 {float(o['c3_auc']):.6f}->{float(n['c3_auc']):.6f}"
            f"  Cat {float(o['cat_auc']):.6f}->{float(n['cat_auc']):.6f}"
            f"  Net {float(o['net_auc']):.6f}->{float(n['net_auc']):.6f}"
            f"  S1 vs one [{float(n['s1_one_low']):+.6f}, {float(n['s1_one_high']):+.6f}]"
            f"  S1-Cat [{float(n['s1_cat_low']):+.6f}, {float(n['s1_cat_high']):+.6f}]")
    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
