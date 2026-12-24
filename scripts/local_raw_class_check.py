#!/usr/bin/env python3
"""Check the raw OpAQ file for extra class (experiment_type 3) data.

Answers two questions for Task 4:
  1. How much class-type data exists in data/opaq_70a.csv and in the clean
     file out/opaq_clean.csv (rows, studies, questions, people, missing
     true_value)?
  2. Does Dohle 2021 have any true_value?
Writes out/local_raw_class_check.txt.
Run: python3 scripts/local_raw_class_check.py
"""
import csv
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import partb_model as pb  # noqa: E402

RAW = "data/opaq_70a.csv"
CLEAN = "out/opaq_clean.csv"
OUT = "out/local_raw_class_check.txt"
MISSING = {"", "na", "nan", "null", "none", "."}


def is_missing(v):
    return v is None or str(v).strip().lower() in MISSING


def main():
    lines = []
    raw = list(csv.DictReader(open(RAW, newline="", encoding="utf-8")))
    lines.append(f"Raw file: {RAW} - {len(raw):,} rows, {len(raw[0])} columns")
    lines.append("Rows by experiment_type (raw): "
                 + ", ".join(f"{k or 'empty'}={v:,}"
                             for k, v in sorted(Counter(r["experiment_type"] for r in raw).items())))
    lines.append("")
    lines.append("Experiment type 3 (class) in the RAW file:")
    cls = [r for r in raw if r["experiment_type"] == "3"]
    by_study = defaultdict(list)
    for r in cls:
        by_study[r["reference_short"]].append(r)
    lines.append(f"  rows {len(cls):,}, studies {len(by_study)}, "
                 f"questions {len({(r['reference_short'], r['anchoring_item']) for r in cls})}, "
                 f"people {len({(r['reference_short'], r['participant_id']) for r in cls}):,}")
    for st, rs in sorted(by_study.items(), key=lambda kv: -len(kv[1])):
        n_q = len({r["anchoring_item"] for r in rs})
        n_p = len({r["participant_id"] for r in rs})
        n_tv_miss = sum(1 for r in rs if is_missing(r["true_value"]))
        n_sc_miss = sum(1 for r in rs if is_missing(r["score"]))
        n_est_miss = sum(1 for r in rs if is_missing(r["estimate"]))
        lines.append(f"  {st:<45} rows {len(rs):>5}  questions {n_q:>3}  people {n_p:>5}  "
                     f"true_value missing {n_tv_miss:>4}  score missing {n_sc_miss:>4}  "
                     f"estimate missing {n_est_miss:>4}")
        tv = sorted({r["true_value"] for r in rs if not is_missing(r["true_value"])})
        if len(tv) <= 8:
            lines.append(f"      true_value values: {tv}")
        else:
            lines.append(f"      true_value: {len(tv)} different values")
    lines.append("")
    lines.append("Dohle 2021 in the RAW file:")
    dohle = [r for r in raw if "dohle" in r["reference_short"].lower()]
    if not dohle:
        lines.append("  no rows found with 'Dohle' in reference_short")
        studies = sorted({r["reference_short"] for r in raw})
        lines.append("  studies with '2021' in the name: "
                     + str([s for s in studies if "2021" in s]))
    else:
        for st, rs in sorted(((s, [r for r in dohle if r["reference_short"] == s])
                              for s in {r["reference_short"] for r in dohle}),
                             key=lambda kv: -len(kv[1])):
            n_tv_miss = sum(1 for r in rs if is_missing(r["true_value"]))
            tv = sorted({r["true_value"] for r in rs if not is_missing(r["true_value"])})
            lines.append(f"  {st:<45} rows {len(rs):>5}  questions "
                         f"{len({r['anchoring_item'] for r in rs}):>3}  "
                         f"experiment_type {dict(Counter(r['experiment_type'] for r in rs))}  "
                         f"true_value missing {n_tv_miss}/{len(rs)}")
            lines.append(f"      true_value non-missing values: {tv[:8]}"
                         + (f" ... ({len(tv)} different)" if len(tv) > 8 else ""))
            anchors = sorted({r["anchor"] for r in rs if not is_missing(r["anchor"])})
            lines.append(f"      anchor values: {anchors[:8]}")
            lines.append(f"      first anchoring item: {rs[0]['anchoring_item'][:80]}")
            lines.append(f"      sample score / restr_score: {rs[0]['score']} / {rs[0]['restr_score']}")
    lines.append("")

    clean = list(csv.DictReader(open(CLEAN, newline="", encoding="utf-8")))
    lines.append(f"Clean file: {CLEAN} - {len(clean):,} rows, {len(clean[0])} columns")
    c_cls = [r for r in clean if r["experiment_type"] == "3"]
    c_out = [r for r in c_cls if r["outlier"] == "1"]
    by_c = defaultdict(list)
    for r in c_cls:
        by_c[r["reference_short"]].append(r)
    lines.append(f"  experiment_type 3 rows: {len(c_cls):,} (outlier = 1: {len(c_out)}), "
                 f"studies {len(by_c)}, questions "
                 f"{len({(r['reference_short'], r['anchoring_item']) for r in c_cls})}")
    for st, rs in sorted(by_c.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"    {st:<45} rows {len(rs):>5}  questions "
                     f"{len({r['anchoring_item'] for r in rs}):>3}  outlier {sum(1 for r in rs if r['outlier'] == '1')}")
    rows_kept = pb.load_rows(CLEAN)
    cells = pb.build_cells(rows_kept)
    c_cells = [c for c in cells if c["type"] == "3"]
    lines.append(f"  model rows (people with 2+ scored questions), class: {len(c_cells):,} rows, "
                 f"{len({c['question'] for c in c_cells})} questions, "
                 f"{len({(c['study'], c['person']) for c in c_cells})} people, "
                 f"{len({c['study'] for c in c_cells})} studies")
    lines.append(f"  all model rows: {len(cells):,}")
    text = "\n".join(lines) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
