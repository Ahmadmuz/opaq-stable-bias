#!/usr/bin/env python3
"""Trace every number in paper/MANUSCRIPT.md back to out/ or study/.

Reads only. Writes paper/trace_numbers_report.txt.

What it does, in the same spirit as referee/collect_review_inputs.py:
  1. Pulls every numeric token from the manuscript body (reference list
     excluded, because reference years and volume numbers are bibliographic).
  2. Builds a set of numeric tokens from all readable text/CSV/Markdown files
     in out/ and study/ (binary files and code files excluded).
  3. Checks each manuscript token against that set, with the same normalisation
     used for decimals, percentages, commas, signs, and Unicode minus.
  4. Runs a fixed list of headline claim checks: each claim must appear in the
     manuscript AND in the named study/ or out/ source file.
  5. Fails (exit 1) if any token is unmatched or any headline check fails.

Run from the repo root (no third-party packages):
    python3 paper/trace_numbers.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
MANUSCRIPT = PAPER / "MANUSCRIPT.md"
REPORT = PAPER / "trace_numbers_report.txt"

CORPUS_DIRS = [ROOT / "out", ROOT / "study"]
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json", ".jsonl"}
SKIP_FILES = {".DS_Store"}
SKIP_PARTS = {"local_backup"}

# A number as written: optional sign, decimal or integer with commas.
NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+\-\u2212]?(?:0?\.\d+|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+))(%?)"
)
URL_RE = re.compile(r"https?://\S+|10\.\d{4,9}/\S+")
YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def canonical(token: str, pct: str = "") -> str:
    """Normalise a numeric token for matching.

    - Unicode minus becomes '-'; leading '+' is dropped.
    - Leading zero before a decimal point is dropped: 0.064 -> .064.
    - A percentage sign is kept as part of the token: 16.1% stays 16.1%.
    - Commas in thousands are removed.
    """
    token = token.replace("\u2212", "-")
    if token.startswith("+"):
        token = token[1:]
    sign = ""
    if token.startswith("-"):
        sign, token = "-", token[1:]
    token = token.replace(",", "")
    if token.startswith("0."):
        token = token[1:]
    elif token.startswith("."):
        pass
    elif token.startswith("0") and len(token) > 1 and token[1].isdigit():
        token = token.lstrip("0") or "0"
    return f"{sign}{token}{pct}"


def numbers_in(text: str, *, drop_urls: bool = False, skip_years: bool = False):
    if drop_urls:
        text = URL_RE.sub(" ", text)
    out = []
    for m in NUM_RE.finditer(text):
        raw, pct = m.group(1), m.group(2)
        if skip_years and not pct and "." not in raw and "," not in raw:
            digits = raw.lstrip("+-")
            if YEAR_RE.match(digits):
                continue
        out.append((raw + pct, canonical(raw, pct)))
    return out


def corpus_tokens():
    seen = {}
    files = []
    for base in CORPUS_DIRS:
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if path.name in SKIP_FILES:
                continue
            if any(part in SKIP_PARTS for part in path.relative_to(ROOT).parts):
                continue
            if path.stat().st_size > 4_000_000:
                continue
            files.append(rel(path))
            for _raw, tok in numbers_in(read_text(path)):
                seen.setdefault(tok, rel(path))
    return seen, files


def manuscript_body(text: str) -> str:
    """Everything before the reference list (tables in the body are kept)."""
    marker = "\n## References\n"
    return text.split(marker, 1)[0] if marker in text else text


def extract_claims(text: str):
    claims = []
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("!["):
            continue
        if not re.search(r"\d", s):
            continue
        claims.append({"line": i, "text": s})
    return claims


def run_headline_checks(manuscript: str, body: str):
    """Fixed claim checks: manuscript text must agree with the source file."""
    checks = []

    def add(cid, claim, source_rel, ok, evidence):
        checks.append({
            "id": cid,
            "claim": claim,
            "source": source_rel,
            "status": "PASS" if ok else "FAIL",
            "evidence": evidence,
        })

    cache = {}

    def src(path):
        if path not in cache:
            cache[path] = read_text(ROOT / path)
        return cache[path]

    def chk(cid, claim, path, pattern, why=""):
        pattern = pattern.replace("\\n", "\n")
        hit = re.search(pattern, src(path), re.S)
        in_ms = all(tok in manuscript for tok in why_tokens.get(cid, []))
        ok = hit is not None and in_ms
        ev = f"source match={bool(hit)}; manuscript contains tokens={in_ms}"
        if hit:
            ev += f"; source says: {hit.group(0)[:160]!r}"
        add(cid, claim, path, ok, ev)

    why_tokens = {}

    def claim_tokens(cid, tokens):
        why_tokens[cid] = tokens

    # --- sample and data ---
    s = "study/reanalysis_summary.txt"
    claim_tokens("R1", ["35 studies", "60,540", "69,034"])
    chk("R1", "Input has 69,034 rows; 35 studies; 60,540 person-question cells",
        s, r"69,034 rows[\s\S]{0,400}?35 studies, 60,540 person-question cells")
    chk("R2", "351 questions and 2,457 pairs in the source report",
        "study/REANALYSIS_REPORT.md",
        r"351 questions; 60,540 person-question\s+cells[\s\S]{0,3500}?2,457 pairs")
    # 351 is in REANALYSIS_REPORT; manuscript must say 351.
    claim_tokens("R2", ["351 questions", "2,457"])

    # --- primary score ---
    claim_tokens("R3", [".064", "[.014, .124]"])
    chk("R3", "Primary mean r = .064, 95% interval [.014, .124]",
        s, r"SCORE: score[\s\S]{0,700}?r = 0\.064\s+95% interval \[0\.014, 0\.124\]")
    claim_tokens("R4", ["16.1%", "12.6", "20.4", "83.9%", "79.6", "87.4"])
    chk("R4", "Person share 16.1% [12.6, 20.4]; residual 83.9% [79.6, 87.4]",
        s, r"Person \(between-person, after question standardization\)\s+16\.1%\s+\[12\.6, 20\.4\]%"
           r"[\s\S]{0,200}?Residual \(person x question \+ error\)\s+83\.9%\s+\[79\.6, 87\.4\]%")
    claim_tokens("R5", [".623", "[.261, .772]", "34", "[17, 144]"])
    chk("R5", "rho_24 = .623 [.261, .772]; minimum k = 34 [17, 144]",
        s, r"24\s+0\.623\s+\[0\.261, 0\.772\][\s\S]{0,350}?Minimum k for rho_k >= \.70: 34 \(95% interval 17 to 144\)")
    claim_tokens("R6", ["+.015", "[−.328, +.391]"])
    chk("R6", "Spearman items vs r = +.015 [−.328, +.391]",
        s, r"Spearman rho = \+0\.015\s+95% interval \[-0\.328, 0\.391\]")
    claim_tokens("R7", [".453", "[.150, .629]", ".713", "[.346, .836]"])
    chk("R7", "Item-count curve: rho_12 = .453 [.150, .629]; rho_36 = .713 [.346, .836]",
        s, r"12\s+0\.453\s+\[0\.150, 0\.629\][\s\S]{0,200}?36\s+0\.713\s+\[0\.346, 0\.836\]")
    claim_tokens("R8", [".126", ".776", "17"])
    chk("R8", "Meta-analytic context: r = .126 gives rho_24 = .776 and min k = 17",
        s, r"meta-analytic r = 0\.126: rho_24 = 0\.776, minimum k = 17")
    claim_tokens("R9", ["−.131", ".774", "2 to 32"])
    chk("R9", "Study r range −.131 to .774; questions per study 2 to 32",
        s, r"Study r range: -0\.131 to 0\.774; questions per study: 2 to 32")

    # --- all four scores ---
    claim_tokens("R10", [".098", "[.055, .157]", "18.5%", "[14.8, 23.8]"])
    chk("R10", "restr_score r = .098 [.055, .157]; person share 18.5% [14.8, 23.8]",
        s, r"SCORE: restr_score[\s\S]{0,700}?r = 0\.098\s+95% interval \[0\.055, 0\.157\]"
           r"[\s\S]{0,400}?18\.5%\s+\[14\.8, 23\.8\]%")
    claim_tokens("R11", [".133", "[.040, .232]", "19.8%", "[14.9, 26.0]"])
    chk("R11", "adjustment r = .133 [.040, .232]; person share 19.8% [14.9, 26.0]",
        s, r"SCORE: adjustment[\s\S]{0,700}?r = 0\.133\s+95% interval \[0\.040, 0\.232\]"
           r"[\s\S]{0,400}?19\.8%\s+\[14\.9, 26\.0\]%")
    claim_tokens("R12", [".078", "[.032, .138]", "19.5%", "[16.1, 23.9]"])
    chk("R12", "absadjustment r = .078 [.032, .138]; person share 19.5% [16.1, 23.9]",
        s, r"SCORE: absadjustment[\s\S]{0,700}?r = 0\.078\s+95% interval \[0\.032, 0\.138\]"
           r"[\s\S]{0,400}?19\.5%\s+\[16\.1, 23\.9\]%")
    claim_tokens("R13", [".723", "[.584, .817]", "22", "[13, 40]"])
    chk("R13", "restr_score rho_24 = .723 [.584, .817]; min k = 22 [13, 40]",
        s, r"SCORE: restr_score[\s\S]{0,2500}?24\s+0\.723\s+\[0\.584, 0\.817\]"
           r"[\s\S]{0,350}?Minimum k for rho_k >= \.70: 22 \(95% interval 13 to 40\)")
    claim_tokens("R14", [".786", "[.503, .879]", "16", "[8, 53]"])
    chk("R14", "adjustment rho_24 = .786 [.503, .879]; min k = 16 [8, 53]",
        s, r"SCORE: adjustment[\s\S]{0,2500}?24\s+0\.786\s+\[0\.503, 0\.879\]"
           r"[\s\S]{0,350}?Minimum k for rho_k >= \.70: 16 \(95% interval 8 to 53\)")
    claim_tokens("R15", [".669", "[.441, .794]", "28", "[15, 71]"])
    chk("R15", "absadjustment rho_24 = .669 [.441, .794]; min k = 28 [15, 71]",
        s, r"SCORE: absadjustment[\s\S]{0,2500}?24\s+0\.669\s+\[0\.441, 0\.794\]"
           r"[\s\S]{0,350}?Minimum k for rho_k >= \.70: 28 \(95% interval 15 to 71\)")

    # --- rules and wording ---
    claim_tokens("R16", [".0886", "not established"])
    chk("R16", "Rule 1 threshold .0886 and the verdict 'not established' are present",
        "study/PREREGISTRATION_STAGE1.md",
        r"r\* = \.0886[\s\S]{0,800}?Not established:\*\* interval includes \.0886")
    chk("R17", "Source report says the 95% interval includes .0886 and verdict is not established",
        "study/REANALYSIS_REPORT.md",
        r"includes \.0886[\s\S]{0,200}?\*\*Verdict: not established\.\*\*")
    claim_tokens("R17", ["includes .0886"])

    # --- cited literature values (checked in study/QUESTIONS.md, which was
    #     built from full texts on 25 Dec 2026) ---
    q = "study/QUESTIONS.md"
    claim_tokens("C1", ["41 studies", "9,825", "146", ".126", ".137", "[.078, .197]", "33"])
    chk("C1", "2024 meta-analysis: 41 studies, N = 9,825, 146 correlations, r = .126, REML .137 [.078, .197], 33 > .30",
        q, r"41 studies, N = 9,825, 146 inter-item correlations\. Mean r = \.126 \(REML \.137, 95% CI \[\.078, \.197\]\); 33 of 146 above \.30")
    claim_tokens("C2", ["N = 78", "four common anchoring scores"])
    chk("C2", "Weber & Röseler (2025): N = 78, four common scores, very low or negative reliability",
        q, r"N = 78; four common anchoring scores; reliabilities were very low or negative")
    claim_tokens("C3", ["N = 898", "four preregistered studies", ".49", ".56"])
    chk("C3", "Röseler et al. (2025): four preregistered studies, N = 898, alpha .49 to .56",
        q, r"Four preregistered studies, N = 898[\s\S]{0,900}?Study 1 α = \.485[\s\S]{0,400}?Study 2 α = \.53 and \.56[\s\S]{0,300}?Study 3\s+α = \.49")
    claim_tokens("C4", ["96 studies"])
    chk("C4", "OpAQ has 96 studies", q, r"Anchored estimates\s+from\s+96 studies")
    claim_tokens("C5", [".064"])
    chk("C5", "Day 1 baseline r = .064 matches the Stage 1 source",
        "out/final_report.md", r"The average r is \*\*\.064\*\*")

    return checks


def main():
    if not MANUSCRIPT.exists():
        print(f"Cannot find {MANUSCRIPT}", file=sys.stderr)
        return 1

    text = read_text(MANUSCRIPT)
    body = manuscript_body(text)
    corpus, corpus_files = corpus_tokens()

    tokens = numbers_in(body, drop_urls=True, skip_years=True)
    unmatched = []
    matched = []
    for raw, tok in tokens:
        if tok in corpus:
            matched.append((raw, tok, corpus[tok]))
        else:
            unmatched.append((raw, tok))

    # de-duplicate unmatched for the report
    unmatched_unique = []
    seen = set()
    for raw, tok in unmatched:
        if tok not in seen:
            seen.add(tok)
            unmatched_unique.append((raw, tok))

    checks = run_headline_checks(text, body)
    failed_checks = [c for c in checks if c["status"] != "PASS"]

    word_count = len(re.findall(r"\S+", text))
    body_word_count = len(re.findall(r"\S+", body))

    lines = []
    lines.append("Number trace — paper/MANUSCRIPT.md against out/ and study/")
    lines.append("Generated by paper/trace_numbers.py (read-only on other folders).")
    lines.append("")
    lines.append(f"Manuscript words: {word_count} total; {body_word_count} before References.")
    lines.append(f"Corpus files read from out/ and study/: {len(corpus_files)}")
    lines.append(f"Numeric tokens extracted from manuscript body: {len(tokens)}")
    lines.append(f"Matched: {len(matched)}; unmatched token types: {len(unmatched_unique)}")
    lines.append("")
    lines.append("## Headline claim checks")
    lines.append("")
    lines.append("| ID | Claim | Source | Status | Evidence |")
    lines.append("|---|---|---|---|---|")
    for c in checks:
        ev = c["evidence"].replace("|", "\\|")
        lines.append(f"| {c['id']} | {c['claim']} | `{c['source']}` | **{c['status']}** | {ev} |")
    lines.append("")
    if failed_checks:
        lines.append("### Failed headline checks")
        for c in failed_checks:
            lines.append(f"- {c['id']}: {c['claim']} — {c['evidence']}")
        lines.append("")
    lines.append("## Unmatched numeric tokens")
    if unmatched_unique:
        lines.append("These tokens in the manuscript body do not appear anywhere in the readable")
        lines.append("text/CSV/Markdown files under out/ or study/.")
        lines.append("")
        lines.append("| Token as written | Canonical form |")
        lines.append("|---|---|")
        for raw, tok in unmatched_unique:
            lines.append(f"| `{raw}` | `{tok}` |")
    else:
        lines.append("None. Every numeric token in the manuscript body matches a token in out/ or study/.")
    lines.append("")
    lines.append("## Notes")
    lines.append("- The reference list is excluded from token extraction, because its years,")
    lines.append("  volume numbers, and DOIs are bibliographic, not results.")
    lines.append("- Years 1900–2100 are skipped as tokens; URLs/DOIs are removed before extraction.")
    lines.append("- Decimals, percentages, comma thousands, signs, and Unicode minus are normalised.")
    lines.append("- Readable corpus: .txt, .md, .csv, .json, .jsonl files in out/ and study/")
    lines.append("  (binary files, code files, and out/local_backup are excluded).")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok = not failed_checks and not unmatched_unique
    print(f"headline checks: {len(checks) - len(failed_checks)}/{len(checks)} PASS")
    print(f"numeric tokens: {len(matched)}/{len(tokens)} matched; unmatched types: {len(unmatched_unique)}")
    for c in failed_checks:
        print(f"  FAIL {c['id']}: {c['claim']} ({c['evidence']})")
    for raw, tok in unmatched_unique[:30]:
        print(f"  UNMATCHED {raw!r} -> {tok!r}")
    if len(unmatched_unique) > 30:
        print(f"  ... and {len(unmatched_unique) - 30} more")
    print(f"wrote {rel(REPORT)}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
