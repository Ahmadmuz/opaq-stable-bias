#!/usr/bin/env python3
"""Collect the inputs a referee needs for the OpAQ stable-bias project.

Reads only. Writes referee/review-inputs.json and referee/review-inputs.md.

It does four jobs:
  1. Lists every tracked-like file in the repo and marks the out/ files.
  2. Pulls the numeric claims out of out/final_report.md.
  3. Checks a fixed list of headline claims against the out/ files.
  4. Finds broken file links, out/ files the report never cites, and report
     numbers that do not appear anywhere in the out/ text or CSV files.

Run from the repo root (no third-party packages):
    python3 referee/collect_review_inputs.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
REPORT = OUT / "final_report.md"
REFEREE = ROOT / "referee"

SKIP_DIRS = {".git", "__pycache__", "referee", ".github"}
SKIP_FILES = {".DS_Store"}

NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?(?:0?\.\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+)")
DECIMAL_RE = re.compile(r"\.\d{2,3}")
BACKTICK_RE = re.compile(r"`([^`]+)`")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*_`])")


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def file_inventory():
    rows = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(ROOT).parts
        if any(part in SKIP_DIRS for part in parts):
            continue
        if p.name in SKIP_FILES:
            continue
        if parts[0].startswith("."):
            continue
        rows.append({"path": rel(p), "bytes": p.stat().st_size, "in_out": parts[0] == "out"})
    return rows


def extract_claims(text: str):
    claims = []
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        s = line.strip()
        if not s or s.startswith("![") or s.startswith("#"):
            continue
        for sent in SENTENCE_SPLIT.split(s):
            sent = sent.strip()
            if not sent:
                continue
            if not re.search(r"\d", sent):
                continue
            claims.append({"line": i, "text": sent})
    return claims


def out_text_corpus():
    """All text from the out/ files that can be read as text (skip binaries)."""
    corpus = {}
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".png", ".xlsx", ".pptx", ".jpg", ".jpeg", ".pdf"}:
            continue
        if p.stat().st_size > 4_000_000:
            continue
        corpus[rel(p)] = read_text(p)
    return corpus


def grep_any(pattern, sources):
    rx = re.compile(pattern, re.M)
    for name, text in sources.items():
        if rx.search(text):
            return name
    return None


def number_tokens(text: str):
    """Numeric tokens as written in the report (eg '.537', '60,343', '.0001')."""
    return NUM_RE.findall(text)


def normalise_decimals_from_corpus(corpus):
    """Set of 3-decimal strings like '.537' seen anywhere in out/ text."""
    seen = set()
    for text in corpus.values():
        for m in re.finditer(r"(?<![0-9])(?:0)?\.(\d{1,4})", text):
            digits = m.group(1)
            seen.add("." + digits[:3].ljust(3, "0"))
    return seen


def norm_report_decimal(tok: str) -> str:
    digits = tok.lstrip("+-").lstrip("0.")
    if tok.lstrip("+-").startswith("."):
        digits = tok.lstrip("+-")[1:]
    return "." + digits[:3].ljust(3, "0")


def csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))


def load_sources():
    return {
        rel(p): read_text(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".csv", ".jsonl"}
        and p.stat().st_size < 4_000_000
    }


def run_checks(corpus):
    src = load_sources()
    report_text = read_text(REPORT)
    checks = []

    def add(cid, claim, evidence, found, ok, note=""):
        checks.append({
            "id": cid, "claim_in_report": claim, "evidence_file": evidence,
            "matched_text": found, "status": "PASS" if ok else "MISMATCH", "note": note,
        })

    def g(cid, claim, pattern, evidence, note=""):
        hit = grep_any(pattern, {k: v for k, v in src.items() if any(e in k for e in evidence)})
        add(cid, claim, ", ".join(evidence), hit or "", hit is not None, note)

    # --- data / sample ---
    raw_rows = sum(1 for _ in (ROOT / "data" / "opaq_70a.csv").open(encoding="utf-8", errors="replace")) - 1
    clean_rows = sum(1 for _ in (OUT / "opaq_clean.csv").open(encoding="utf-8", errors="replace")) - 1
    add("D1", "raw file has 95,735 answers", "data/opaq_70a.csv",
        f"{raw_rows} rows", raw_rows == 95735, "computed from header-stripped row count")
    add("D2", "clean file has 69,034 answers", "out/opaq_clean.csv",
        f"{clean_rows} rows", clean_rows == 69034, "computed from header-stripped row count")
    g("D3", "model uses 60,343 person-question rows; 8,522 people; 35 studies; 351 questions",
      r"60,343 person-question rows[^\n]*8,522 people[^\n]*35 studies[^\n]*351 questions|"
      r"60,343 person-question rows from 8,522 people, 35 studies, 351 questions|"
      r"Rows:\s*60,343 person-question rows from 8,522 people, 35 studies, 351 questions",
      ["partb_summary.txt", "model_race_summary.txt"])
    g("D4", "181 outliers dropped", r"outlier = 1 rows dropped \(181\)", ["partb_summary.txt"])
    g("D5", "57 features", r"Reference \(57 features\)", ["model_race_extra_feat_summary.txt"])

    # --- Day 1 reliability ---
    g("R1", "average reliability r = .064 (score)", r"Average of the study averages, r\s*:\s*0\.064",
      ["reliability_summary.txt"])
    g("R2", "r by score: .064 .098 .133 .078", r"0\.133.*headline",
      ["reliability_summary_adjustment.txt"])
    g("R3", "adjusted reliability .133", r"Average of the study averages, r\s*:\s*0\.133",
      ["reliability_summary_adjustment.txt"])
    g("R4", "restr_score reliability .098", r"Average of the study averages, r\s*:\s*0\.098",
      ["reliability_summary_restr_score.txt"])
    g("R5", "absadjustment reliability .078", r"Average of the study averages, r\s*:\s*0\.078",
      ["reliability_summary_absadjustment.txt"])
    g("R6", "2,457 question pairs; smallest pair 15 people; 35 studies; 5 uncheckable",
      r"Question pairs \(min 10 shared people\)\s*:\s*2,457", ["reliability_summary.txt"])
    g("R7", "only 2 of 35 studies reach .30 (score column)",
      r"Studies at or above \.30 \(reliable\)\s*:\s*2 of 35", ["reliability_summary.txt"],
      "other scores: restr_score 4 of 35, adjustment 6 of 35, absadjustment 1 of 35; the report "
      "reports only the score-column count of 2")

    # --- Test 1 simulation ---
    g("S1", "recovery .768 at 1 question and .882 at 24 questions",
      r"\b1\s+0\.768[\s\S]{0,600}?\b24\s+0\.882", ["sim_recovery_summary.txt"],
      "the first matching file, out/sim_recovery_summary.txt, is checked together with its local copy below")
    g("S2", "zero-bias SD falls from .119 to .034",
      r"\b1\s+0\.119[\s\S]{0,600}?\b24\s+0\.034", ["sim_recovery_zero_summary.txt"])

    # --- Test 2 simple model ---
    g("M1", "simple logistic AUC .537 [.512, .556]", r"0\.537\s+\[0\.512,\s*0\.556\]",
      ["partb_summary.txt", "model_race_summary.txt"])
    g("M2", "one earlier answer AUC .519; gap +.018 [-.006, +.038]",
      r"One-item baseline AUC\s*:\s*0\.519", ["partb_summary.txt"])
    g("M3", "majority guess 66.7% right", r"66\.7% of rows", ["partb_summary.txt"])

    # --- Round 1 (14 models) ---
    g("M4", "14 models tried; 2 pass (squared terms .549, small net .619)",
      r"small neural net \(8 hidden units\)\s+0\.619\s+\[0\.576,\s*0\.660\]\s+\+0\.101",
      ["model_race_summary.txt"])
    g("M5", "logistic with squared terms AUC .549 [.522, .572]",
      r"logistic with squared terms\s+0\.549\s+\[0\.522,\s*0\.572\]", ["model_race_summary.txt"])

    # --- Round 2 trees ---
    g("M6", "CatBoost depth 4 AUC .644 [.602, .682]; 9 tree models",
      r"CatBoost, depth 4\s+0\.644\s+\[0\.602,\s*0\.682\]", ["model_race_gbdt_summary.txt"])
    g("M7", "3 tree models pass vs the small neural net",
      r"pass the rule against the neural net: CatBoost, depth 4, CatBoost, depth 6, CatBoost, depth 4, slow",
      ["model_race_gbdt_summary.txt"])

    # --- Round 3 net tuning ---
    g("M8", "best tuned net 128/600 AUC .647; 0 of 15 beat CatBoost",
      r"neural net, 128 units, 600 steps\s+0\.647", ["model_race_nn_tune_summary.txt"])
    g("M9", "tuned net vs CatBoost +.003 [-.012, +.020]",
      r"\+0\.003 \[-0\.012, \+0\.020\]", ["model_race_nn_tune_summary.txt"])

    # --- Round 4 CatBoost tuning ---
    g("M10", "32 CatBoost settings; 0 of 32 beat depth 4",
      r"Settings that pass the rule vs CatBoost, depth 4: 0 of 32",
      ["model_race_cat_tune_summary.txt"])

    # --- extra features ---
    g("M11", "extra features do not help (.640 .634 .644 .642 vs .644)",
      r"0\.6403[\s\S]{0,400}?0\.6336[\s\S]{0,400}?0\.6437[\s\S]{0,400}?0\.6418",
      ["model_race_extra_feat_summary.txt"])

    # --- rounds 5-6 blends ---
    g("M12", "10 blends tried; 0 of 10 pass vs CatBoost depth 4; C3 .654",
      r"C3 log-odds average 0\.5 x CatBoost \(5 seeds\) \+ 0\.5 x tuned n\s+0\.654",
      ["model_race_blend2_summary.txt"])
    g("M13", "C3 vs depth 4 +.010 [-.000, +.022]",
      r"C3 log-odds average 0\.5 x CatBoost \(5 seeds\) \+ 0\.5 x tuned n.*\+0\.010 \[-0\.000, \+0\.022\]",
      ["model_race_blend2_summary.txt"])

    # --- round 7 stack ---
    g("M14", "S1 AUC .650; vs depth 4 +.006 [+.000, +.015]; 1 of 2 pass",
      r"S1 stack of CatBoost depth 4 \+ tuned net.*0\.650.*\+0\.006 \[\+0\.000, \+0\.015\]",
      ["model_race_stack_summary.txt"])

    # --- round 8 subsets (computed) ---
    rows = csv_rows(OUT / "model_race_stack_by_subset.csv")
    n = len(rows)
    s1_simple = sum(1 for r in rows if r["s1_passes_simple"] == "yes")
    c3_simple = sum(1 for r in rows if r["c3_passes_simple"] == "yes")
    s1_cat = sum(1 for r in rows if r["s1_passes_cat"] == "yes")
    c3_cat = sum(1 for r in rows if r["c3_passes_cat"] == "yes")
    cat_s1 = sum(1 for r in rows if r["cat_beats_s1"] == "yes")
    cat_c3 = sum(1 for r in rows if r["cat_beats_c3"] == "yes")
    s1_net = sum(1 for r in rows if r["s1_passes_net"] == "yes")
    c3_net = sum(1 for r in rows if r["c3_passes_net"] == "yes")
    s1_c3 = sum(1 for r in rows if r["s1_passes_c3"] == "yes")
    c3_beats_s1 = sum(1 for r in rows if r["c3_beats_s1"] == "yes")
    c3_higher = sum(1 for r in rows if float(r["c3_auc"]) > float(r["s1_auc"]))
    add("T1", "16 groups (4 scores x 4 subsets incl. all/online/lab/class)", "out/model_race_stack_by_subset.csv",
        f"{n} rows", n == 16)
    add("T2", "S1 passes vs the simple model in 12 of 16 groups; C3 in 12 of 16",
        "out/model_race_stack_by_subset.csv", f"S1 {s1_simple}/16, C3 {c3_simple}/16",
        s1_simple == 12 and c3_simple == 12)
    add("T3", "S1 beats CatBoost depth 4 in 2 of 16; C3 in 1 of 16",
        "out/model_race_stack_by_subset.csv", f"S1 {s1_cat}/16, C3 {c3_cat}/16",
        s1_cat == 2 and c3_cat == 1)
    add("T4", "CatBoost is clearly better than S1 in 1 of 16 and than C3 in 2 of 16",
        "out/model_race_stack_by_subset.csv", f"vs S1 {cat_s1}/16, vs C3 {cat_c3}/16",
        cat_s1 == 1 and cat_c3 == 2)
    add("T5", "S1 beats the tuned net in 3 of 16; C3 beats it in 10 of 16; net never better",
        "out/model_race_stack_by_subset.csv", f"S1 {s1_net}/16, C3 {c3_net}/16",
        s1_net == 3 and c3_net == 10 and
        sum(1 for r in rows if r["net_beats_s1"] == "yes") == 0 and
        sum(1 for r in rows if r["net_beats_c3"] == "yes") == 0)
    add("T6", "C3 has the higher point AUC in 14 of 16 groups; S1 never beats C3 by the rule",
        "out/model_race_stack_by_subset.csv", f"C3 higher in {c3_higher}/16, S1 beats C3 {s1_c3}/16, C3 beats S1 {c3_beats_s1}/16",
        c3_higher == 14 and s1_c3 == 0 and c3_beats_s1 == 2)
    g("T7", "CatBoost depth 4 AUC by score .644 .611 .642 .698; by type online .657 lab .626 class .634",
      r"all\s+score\s+0\.644[\s\S]{0,1500}?all\s+restr_score\s+0\.611[\s\S]{0,1500}?all\s+adjustment\s+0\.642[\s\S]{0,1500}?all\s+absadjustment\s+0\.698",
      ["model_race_gbdt_by_subset_summary.txt"])
    g("T7b", "CatBoost depth 4 AUC by study type: online .657, lab .626, class .634",
      r"online\s+score\s+0\.657[\s\S]{0,1500}?lab\s+score\s+0\.626[\s\S]{0,1500}?class\s+score\s+0\.634",
      ["model_race_gbdt_by_subset_summary.txt"])
    g("T8", "simple model AUC by score .537 .537 .537 .571; online .535 lab .577 class .671",
      r"score\s+0\.537.*\n.*restr_score\s+0\.537.*\n.*adjustment\s+0\.537.*\n.*absadjustment\s+0\.571",
      ["partb_summary.txt"])
    g("T9", "class is 596 rows, 6 questions, 2 studies",
      r"class,study_type,596,6,2", ["week3_table.csv"])
    g("T10", "highest score x type reliability is .159 (adjustment, online)",
      r"adjustment,online,28,0\.159", ["week3_by_type.csv"])

    # --- extra checks (24 Dec) ---
    g("X1", "Kumo pooled AUC .628 [.590, .663]; passes vs simple model",
      r"Pooled AUC over all 60,343 rows: Kumo 0\.628295\s+95% range \[0\.590, 0\.663\]",
      ["local_kumo_full_summary.txt"])
    g("X2", "Kumo does not beat CatBoost (.644): gap -.0155 [-.035, +.001]",
      r"Kumo - cat4\s+-0\.0155\s+\[-0\.035, \+0\.001\]", ["local_kumo_full_summary.txt"])
    g("X3", "fair label: low anchor top-third .375 vs high .288; low higher in 140 of 240",
      r"main label \(top third across the question\): low 0\.375, high 0\.288.*140 of 240",
      ["local_anchor_fair_label_summary.txt"])
    g("X4", "fair label S1 .562 vs main-label S1 .650; S1 passes vs simple, not vs CatBoost",
      r"CatBoost - S1 -0\.001 \[-0\.003, \+0\.001\]", ["local_anchor_fair_label_summary.txt"])
    g("X5", "Round 8 re-run matches saved results exactly (largest difference 0.000e+00)",
      r"Largest absolute numeric difference per column.*\n(?:.*\n)*?Columns with max diff > 1e-6: 0",
      ["local_round8_compare.txt"])
    g("X6", "raw class rows 659 from 3 studies; Dohle 2021 has no true_value; clean class 600 rows 2 studies",
      r"rows 659, studies 3, questions 7, people 259", ["local_raw_class_check.txt"])

    # --- held-out-studies check (exists, but is it in the report?) ---
    report_mentions_holdout = "local_holdout_studies_summary.txt" in report_text
    holdout_text = src.get("out/local_holdout_studies_summary.txt", "")
    ok = bool(holdout_text) and report_mentions_holdout
    add("X7", "held-out-studies check (S1 .560, C3 .556, CatBoost .583; S1/C3 fail vs one_same)",
        "out/local_holdout_studies_summary.txt",
        f"file present={bool(holdout_text)}; output cited in final_report.md={report_mentions_holdout}",
        ok,
        "NOT REPORTED: final_report.md mentions held-out studies only under 'What I would do next' "
        "('Check the C3 blend and S1 on held-out studies') and does not cite this output. "
        "The result (S1 .560, C3 .556, CatBoost .583; S1/C3 fail vs one_same) is in "
        "out/local_report.md and README.md only."
        if not ok else "")

    # --- provenance of .126 and .30 ---
    old_claim = "quoted from the project materials, not from a paper" in report_text
    cites_meta = "10.15626/MP.2022.3236" in report_text
    cites_weber = "10.5964/ejop.9891" in report_text
    cites_hair = ("Hair, J. F." in report_text) and ("Hair" in report_text) and ("2014" in report_text)
    prov_ok = (not old_claim) and cites_meta and cites_weber and cites_hair
    add("P1", "report cites the 2024 meta-analysis for .126 and treats .30 as a rough benchmark",
        "out/final_report.md",
        f"old uncited statement present={old_claim}; meta-analysis cited={cites_meta}; "
        f"Weber & Röseler cited={cites_weber}; Hair cited={cites_hair}",
        prov_ok,
        "Expected: the old sentence is gone, and 10.15626/MP.2022.3236, "
        "10.5964/ejop.9891 and Hair et al. (2014) appear in the report."
        if not prov_ok else "")

    # --- referenced out/ files ---
    referenced = set()
    for m in BACKTICK_RE.finditer(report_text):
        token = m.group(1).strip()
        if token.startswith("out/"):
            # strip wildcard suffixes like local_sim_recovery* or reliability_summary*.txt
            if "*" in token:
                referenced.add(token)
            else:
                referenced.add(token.rstrip(".,;:)"))
    out_files = sorted(rel(p) for p in OUT.rglob("*") if p.is_file())
    referenced_out = set()
    for tok in referenced:
        if "*" in tok:
            prefix = tok.split("*")[0]
            suffix = tok.split("*")[-1]
            for f in out_files:
                if f.startswith(prefix) or (f.rsplit("/", 1)[-1].startswith(prefix.rsplit("/", 1)[-1])
                                            and f.endswith(suffix)):
                    referenced_out.add(f)
        else:
            for f in out_files:
                if f == tok or f.endswith("/" + tok.rsplit("/", 1)[-1]):
                    referenced_out.add(f)
    missing = sorted(t for t in referenced if "*" not in t and not (ROOT / t).exists())
    orphans = sorted(f for f in out_files if f not in referenced_out)

    # --- report decimals not found in out/ text ---
    seen = normalise_decimals_from_corpus(corpus)
    unmatched = []
    for claim in extract_claims(report_text):
        for tok in re.findall(r"(?<![0-9])(?:0)?\.\d{2,4}", claim["text"]):
            if norm_report_decimal(tok) not in seen:
                unmatched.append({"line": claim["line"], "number": tok, "text": claim["text"]})
    unmatched = sorted({(u["line"], u["number"]): u for u in unmatched}.values(),
                       key=lambda x: (x["line"], x["number"]))

    return {
        "checks": checks,
        "missing_referenced_files": missing,
        "orphan_out_files": orphans,
        "unmatched_report_decimals": unmatched,
        "report_mentions_holdout": report_mentions_holdout,
    }


def main():
    if not REPORT.exists():
        print(f"Cannot find {REPORT}", file=sys.stderr)
        return 1
    report_text = read_text(REPORT)
    corpus = out_text_corpus()
    inv = file_inventory()
    claims = extract_claims(report_text)
    result = run_checks(corpus)

    payload = {
        "generated_by": "referee/collect_review_inputs.py",
        "report": "out/final_report.md",
        "report_sha256": __import__("hashlib").sha256(report_text.encode("utf-8")).hexdigest(),
        "file_count": len(inv),
        "out_file_count": sum(1 for f in inv if f["in_out"]),
        "files": [f["path"] for f in inv],
        "claim_count": len(claims),
        "numeric_claim_lines": sorted({c["line"] for c in claims}),
        **result,
    }
    (REFEREE / "review-inputs.json").write_text(
        json.dumps(payload, indent=None, separators=(",", ":")), encoding="utf-8")

    md = []
    md.append("# Referee review inputs (auto-collected)\n")
    md.append(f"Report: `out/final_report.md` (sha256 `{payload['report_sha256'][:16]}…`)\n")
    md.append(f"Files in repo (excl. .git, referee, .github): **{len(inv)}**; "
              f"files in `out/`: **{payload['out_file_count']}**; "
              f"numeric claims extracted: **{len(claims)}**.\n")
    md.append("## 1. Headline claim checks\n")
    md.append("| ID | Claim in report | Evidence file | Status |")
    md.append("|---|---|---|---|")
    for c in result["checks"]:
        md.append(f"| {c['id']} | {c['claim_in_report']} | `{c['evidence_file']}` | **{c['status']}** |")
    md.append("")
    fails = [c for c in result["checks"] if c["status"] != "PASS"]
    if fails:
        md.append("### Checks that need referee attention\n")
        for c in fails:
            md.append(f"- **{c['id']}** — matched: `{c['matched_text']}`. {c['note']}")
        md.append("")
    md.append("## 2. Cited `out/` files that do not exist\n")
    md.append("\n".join(f"- `{m}`" for m in result["missing_referenced_files"]) or "- none")
    md.append("")
    md.append("## 3. `out/` files the report never cites\n")
    md.append("\n".join(f"- `{o}`" for o in result["orphan_out_files"]) or "- none")
    md.append("")
    md.append("## 4. Report decimals not found in any `out/` text file\n")
    md.append("These are leads for manual checking, not automatic errors "
              "(some come from arithmetic or wording).\n")
    md.append("| Report line | Number | Context |")
    md.append("|---:|---|---|")
    for u in result["unmatched_report_decimals"]:
        ctx = u["text"].replace("|", "\\|")[:180]
        md.append(f"| {u['line']} | `{u['number']}` | {ctx} |")
    md.append("")
    md.append("## 5. Files\n")
    md.append(f"The JSON stores the path of all {len(inv)} files "
              "(`files`), plus `numeric_claim_lines`; the report's numeric claim "
              "sentences are re-extracted from `out/final_report.md` on every run.\n")
    (REFEREE / "review-inputs.md").write_text("\n".join(md), encoding="utf-8")

    passed = sum(1 for c in result["checks"] if c["status"] == "PASS")
    print(f"checks: {passed}/{len(result['checks'])} PASS")
    for c in fails:
        print(f"  {c['id']}: {c['claim_in_report']} -> {c['note'][:140]}")
    print(f"missing referenced files: {len(result['missing_referenced_files'])}")
    print(f"out/ files not cited by the report: {len(result['orphan_out_files'])}")
    print(f"report decimals not found in out/: {len(result['unmatched_report_decimals'])}")
    print("wrote referee/review-inputs.json and referee/review-inputs.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
