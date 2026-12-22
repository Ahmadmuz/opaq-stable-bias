"""Clean the OpAQ item-level file for the project.

Input:  data/opaq_70a.csv   (from https://osf.io/download/s4zgw/)
Output: out/opaq_clean.csv  (39 columns: the raw 40 minus zsta, which is
                            empty in every row; the blank first column is
                            kept as row_id)

Rules, applied in this order (a row can fail more than one rule, so the
order changes the counts):
  1. drop rows with no anchor
  2. drop rows with no true value
  3. drop rows with no estimate
  4. drop rows where anchor == true value

After rule 4 every row has a finite score, restr_score, adjustment and
absadjustment. Run this file from the project root:
    python3 scripts/clean_opaq.py

The counts in the checks describe opaq_70a.csv as downloaded on 19 Dec 2026.
If the OSF file changes, the script stops on the first count that moved.

Notes for later:
  * row_id: the unique row key. The raw file has no name on its first
    column, so this script calls it row_id. Do not use id as a key: in the
    raw file 3 studies reuse it (mostly Bahník, 2021b); in the clean file
    it repeats in 2 studies (Röseler & Röseler, 2017; Pavlovic, 2022).
  * Rule 4 drops 1,115 rows. In 1,102 of them the score in the raw file is
    Inf or -Inf (divide by zero), and restr_score is 1 or 0. If you analyse
    restr_score on its own, you can add those rows back from the raw file.
  * outlier: keep it as it is. The authors flag a row when a z-score is
    5 or more (zmax = 5) on estimate, adjustment, absadjustment or score.
    To run without flagged rows, keep outlier == 0 or outlier == NA
    (drop only the 181 rows with outlier = 1). In pandas, do not write
    df.outlier != 1: NA becomes NaN, and that filter would drop the
    6,425 NA rows too. outlier = NA means no z-score could be computed:
    in the clean rows that is 18 study-items that had a row with
    anchor = true value (score = Inf) in the raw file.
  * published: the authors' R script reads it as 0 = unpublished,
    1 = pre-print, 2 = peer-reviewed. labels.txt only lists 0 and 1.
  * anchorhigh: high means the larger anchor of the design, not "above
    the true value". It is not always set correctly: in 60 study-items
    (8,134 clean rows) every anchor value has the same anchorhigh, and
    56 study-items have more than 2 anchor values. Check it per
    study-item (or build high/low from the anchor values for the 273
    study-items that have exactly 2 anchors) before you use it.
"""
import csv
import math
from collections import Counter, defaultdict

SRC = "data/opaq_70a.csv"
OUT = "out/opaq_clean.csv"
NA = {"NA", "", "NaN"}
STUDY_COLS = ["tasktype", "direction", "incentive", "comparative_question",
              "experiment_type", "stimulitype", "sampletype", "scaletype",
              "anchortype", "published"]


def has(r, k):
    return r[k] not in NA


def finite(x):
    try:
        return math.isfinite(float(x))
    except ValueError:
        return False


def main():
    with open(SRC, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames)
        rows = list(reader)

    assert header[0] == "" and len(header) == 40, header[:3]
    # zsta is empty in every row of the raw file, so it is not copied.
    out_header = ["row_id"] + [c for c in header[1:] if c != "zsta"]

    kept = []
    dropped = Counter()
    for r in rows:
        if not has(r, "anchor"):
            dropped["no anchor"] += 1
        elif not has(r, "true_value"):
            dropped["no true value"] += 1
        elif not has(r, "estimate"):
            dropped["no estimate"] += 1
        elif float(r["anchor"]) == float(r["true_value"]):
            dropped["anchor = true value"] += 1
        else:
            r["row_id"] = r[""]
            kept.append(r)

    # Stop if the input file is not the one these counts describe.
    assert len(rows) == 95_735, len(rows)
    assert len(kept) == 69_034, len(kept)
    assert len({r["row_id"] for r in kept}) == len(kept), "row_id must be unique"
    assert dropped == {"no anchor": 4_280, "no true value": 20_539,
                       "no estimate": 767, "anchor = true value": 1_115}, dropped
    for col in ("score", "restr_score", "adjustment", "absadjustment"):
        assert all(finite(r[col]) for r in kept), col
    assert all(not has(r, "zsta") for r in kept), "zsta is expected to be empty"

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_header, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)

    # ---- facts to print ----
    studies = {r["reference_short"] for r in kept}
    people = {(r["reference_short"], r["participant_id"]) for r in kept}
    items = {r["anchoring_item"] for r in kept}
    study_items = {(r["reference_short"], r["anchoring_item"]) for r in kept}
    per_person = defaultdict(set)
    per_study = defaultdict(set)
    for r in kept:
        per_person[(r["reference_short"], r["participant_id"])].add(r["anchoring_item"])
        per_study[r["reference_short"]].add(r["anchoring_item"])
    multi_people = sum(1 for v in per_person.values() if len(v) >= 2)
    multi_studies = sum(1 for v in per_study.values() if len(v) >= 2)

    print(f"read  {len(rows):,} rows from {SRC}")
    for k in ["no anchor", "no true value", "no estimate", "anchor = true value"]:
        print(f"  drop {dropped[k]:>6,}  {k}")
    print(f"wrote {len(kept):,} rows ({len(kept)/len(rows):.0%}) to {OUT}")
    print(f"columns: {len(out_header)} (row_id is the first column; zsta is left out)")
    print(f"studies: {len(studies)}  people: {len(people):,}  items: {len(items)}  study-items: {len(study_items)}")
    print(f"people with 2+ scored items: {multi_people:,}")
    print(f"studies with 2+ scored items: {multi_studies}")
    print("outlier in the clean rows:", dict(Counter(r["outlier"] for r in kept)))
    ah = defaultdict(set)
    for r in kept:
        ah[(r["reference_short"], r["anchoring_item"])].add((r["anchor"], r["anchorhigh"]))
    flat = [k for k, v in ah.items()
            if len({a for a, h in v}) > 1 and len({h for a, h in v}) == 1]
    flat_rows = sum(1 for r in kept if (r["reference_short"], r["anchoring_item"]) in set(flat))
    many = sum(1 for v in ah.values() if len({a for a, h in v}) > 2)
    print(f"anchorhigh same for every anchor value: {len(flat)} study-items, {flat_rows:,} rows")
    print(f"study-items with more than 2 anchor values: {many}")
    print("published in the clean rows (R script: 0=unpublished, 1=pre-print, 2=peer-reviewed):",
          dict(sorted(Counter(r["published"] for r in kept).items())))
    print("missing values in the study-detail columns:")
    for c in STUDY_COLS + ["sex", "age", "anchorhigh"]:
        miss = sum(1 for r in kept if not has(r, c))
        print(f"  {c:<20} {miss:>6,} missing")
    nat_na = sum(1 for r in kept if r["nationality"] in NA)
    nat_nr = sum(1 for r in kept if r["nationality"] == "not reported")
    nat_country = len(kept) - nat_na - nat_nr
    print(f"  {'nationality':<20} {nat_na:>6,} NA, {nat_nr:,} 'not reported', {nat_country:,} country")
    scores = [float(r["score"]) for r in kept]
    outside = sum(1 for s in scores if s < 0 or s > 1)
    print(f"score range: {min(scores):.3f} to {max(scores):.3f}; {outside:,} rows outside 0-1")


if __name__ == "__main__":
    main()
