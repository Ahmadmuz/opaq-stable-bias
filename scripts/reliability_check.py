"""Week 1 example: the reliability check on the clean OpAQ file.

Question: if I know how a person answered question 1, can I guess their
answer on question 2?

Run from the project root:

    python3 scripts/reliability_check.py               # uses the score column
    python3 scripts/reliability_check.py restr_score   # or another score

The optional first argument picks the score column (default: score).
Allowed: score, restr_score, adjustment, absadjustment.

It reads out/opaq_clean.csv and writes:
    out/reliability_by_study.csv   one row per study (35 rows + 5 "no pair")
    out/reliability_pairs.csv      one row per question pair (2,457 rows)
    out/reliability_summary.txt    the numbers to quote
    out/fig_reliability.png        the figure (or .svg when matplotlib is missing)

With a column other than score, the files get a suffix, for example
out/reliability_by_study_restr_score.csv.

Rules used, and why:
  * score: 0 = the estimate stayed on the anchor, 1 = it landed on the
    true value. restr_score is the same score cut off at 0 and 1.
  * Keep the studies with 2 or more scored questions.
  * One row per person, one column per question. If a person answered the
    same question twice (590 answers in 2 studies: the same item with
    anchors 20 and 80), average those rows first, so each person counts
    once per question.
  * Correlate every pair of questions across the people who answered BOTH
    questions. A pair counts when at least MIN_PEOPLE people answered both.
    Pairs where one question has the same value for everyone are skipped
    (r has no meaning then).
  * A study's r = the mean of its pair r's. The overall number = the mean
    of the study r's, so each study counts once. Compare it with the
    published overall average r = .126 and the .30 line for "reliable".
"""
import csv
import math
import os
import sys
from collections import defaultdict
from xml.sax.saxutils import escape

SRC = "out/opaq_clean.csv"
OUT_DIR = "out"
SCORE_COLS = ("score", "restr_score", "adjustment", "absadjustment")
MIN_PEOPLE = 10      # a question pair needs at least this many shared people
PUBLISHED_R = 0.126  # published overall average (41 studies, 9,825 people)
RELIABLE_R = 0.30    # rule of thumb: a score is "reliable" at about .30

X_MIN, X_MAX = -0.25, 0.92   # x-axis range of the figure (r values)
ACCENT = "#5e774e"
INK = "#1a1a1d"
SOFT = "#5c5c66"
GRID = "#e5e9e3"


def two_dec(v):
    """Two decimals, and never "-0.00" for a value that rounds to zero."""
    return "0.00" if abs(v) < 0.005 else f"{v:.2f}"


def pearson(xs, ys):
    """Pearson correlation r between two lists of numbers. None if undefined."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def read_rows(path, score):
    """Read the four columns the check needs."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((r["reference_short"], r["participant_id"],
                         r["anchoring_item"], float(r[score])))
    return rows


def main():
    score = sys.argv[1] if len(sys.argv) > 1 else "score"
    if score not in SCORE_COLS:
        sys.exit(f"Unknown score column {score!r}. "
                 f"Use one of: {', '.join(SCORE_COLS)}")
    suffix = "" if score == "score" else "_" + score

    rows = read_rows(SRC, score)
    assert len(rows) == 69_034, len(rows)

    # study -> person -> question -> [scores]  (a list holds repeats)
    wide = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for study, person, item, s in rows:
        wide[study][person][item].append(s)

    # Step 2: keep the studies with 2 or more scored questions.
    multi = {s: p for s, p in wide.items()
             if len({it for q in p.values() for it in q}) >= 2}
    assert len(wide) == 71 and len(multi) == 40, (len(wide), len(multi))

    # Repeats: the same person answered the same question more than once.
    bursts = [v for p in wide.values() for q in p.values() for v in q.values()
              if len(v) > 1]
    dup_answers, dup_rows = len(bursts), sum(len(v) for v in bursts)
    assert (dup_answers, dup_rows) == (590, 1_180), (dup_answers, dup_rows)

    by_study = []   # one dict per study with 2+ questions
    all_pairs = []  # one tuple per valid question pair
    smallest = None
    for study, people in multi.items():
        questions = sorted({it for q in people.values() for it in q})

        # Step 3: one row per person, one column per question.
        # Repeats on the same question are averaged here.
        table = {person: {it: sum(v) / len(v) for it, v in q.items()}
                 for person, q in people.items()}

        # Step 4: correlate every pair of questions.
        pair_r = []
        for i in range(len(questions)):
            for j in range(i + 1, len(questions)):
                a, b = questions[i], questions[j]
                both = [(table[p][a], table[p][b]) for p in table
                        if a in table[p] and b in table[p]]
                if len(both) < MIN_PEOPLE:
                    continue
                smallest = len(both) if smallest is None else min(smallest, len(both))
                r = pearson([x for x, _ in both], [y for _, y in both])
                if r is None:
                    continue
                pair_r.append(r)
                all_pairs.append((study, a, b, len(both), r))

        # Step 5: the study's r = the mean of its pair r's.
        mean_r = sum(pair_r) / len(pair_r) if pair_r else None
        by_study.append({
            "reference_short": study,
            "questions": len(questions),
            "people": len(table),
            "pairs": len(pair_r),
            "mean_r": mean_r,
            "min_r": min(pair_r) if pair_r else None,
            "max_r": max(pair_r) if pair_r else None,
        })

    checked = sorted((d for d in by_study if d["mean_r"] is not None),
                     key=lambda d: -d["mean_r"])
    skipped = [d for d in by_study if d["mean_r"] is None]
    means = [d["mean_r"] for d in checked]
    overall = sum(means) / len(means)
    middle = len(means) // 2
    ordered = sorted(means)
    median = (ordered[middle] if len(means) % 2
              else (ordered[middle - 1] + ordered[middle]) / 2)
    weighted = sum(p[4] for p in all_pairs) / len(all_pairs)

    os.makedirs(OUT_DIR, exist_ok=True)

    def out(name):
        base, ext = os.path.splitext(name)
        return os.path.join(OUT_DIR, base + suffix + ext)

    def r3(x):
        return "" if x is None else f"{x:.3f}"

    # ---- per-study table ----
    cols = ["reference_short", "questions", "people", "pairs",
            "mean_r", "min_r", "max_r"]
    with open(out("reliability_by_study.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for d in checked + skipped:
            w.writerow([d["reference_short"], d["questions"], d["people"],
                        d["pairs"], r3(d["mean_r"]), r3(d["min_r"]),
                        r3(d["max_r"])])

    # ---- pair table ----
    with open(out("reliability_pairs.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference_short", "question_a", "question_b", "people", "r"])
        for study, a, b, n, r in all_pairs:
            w.writerow([study, a, b, n, f"{r:.3f}"])

    # ---- summary ----
    above_pub = sum(1 for v in means if v >= PUBLISHED_R)
    above_rel = sum(1 for v in means if v >= RELIABLE_R)

    def row(label, value):
        return f"{label:<39}: {value}"

    lines = [
        f"Reliability check - {SRC} - score column: {score}",
        "",
        row("Rows read", f"{len(rows):,}"),
        row("Studies in the clean file", len(wide)),
        row("Studies with 2+ questions", len(multi)),
        row("Repeated person-question answers",
            f"{dup_answers} answers ({dup_rows:,} rows) -> averaged first"),
        row("Studies with at least one valid pair", len(checked)),
        row("Studies with no shared people", len(skipped)),
        row(f"Question pairs (min {MIN_PEOPLE} shared people)",
            f"{len(all_pairs):,}"),
        row("Smallest number of shared people", smallest),
        "",
        f"RESULT ({score} column)",
        row("Average of the study averages, r", f"{overall:.3f}   <- headline number"),
        row("Median of the study averages, r", f"{median:.3f}"),
        row(f"Average over all {len(all_pairs):,} pairs, r", f"{weighted:.3f}"),
        row("Lowest study average, r", f"{min(means):.3f}"),
        row("Highest study average, r", f"{max(means):.3f}"),
        row("Studies at or above .126", f"{above_pub} of {len(checked)}"),
        row("Studies at or above .30 (reliable)", f"{above_rel} of {len(checked)}"),
        "",
        f"Compare: published overall average r = {PUBLISHED_R:.3f}; "
        f"line for reliable = {RELIABLE_R:.2f}.",
        f"Rule: a question pair counts when at least {MIN_PEOPLE} people answered both.",
        "",
        "Studies that cannot be checked (no person answered both questions):",
    ]
    for d in skipped:
        lines.append(f"  - {d['reference_short']}: {d['questions']} questions, "
                     f"{d['people']} people, 0 shared answers")
    lines += ["", "Highest study averages (r):"]
    for d in checked[:5]:
        lines.append(f"  {d['mean_r']:.3f}  {d['reference_short']} "
                     f"({d['questions']} questions, {d['people']} people, "
                     f"{d['pairs']} pairs)")
    text = "\n".join(lines) + "\n"
    with open(out("reliability_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)

    # ---- figure ----
    fig = make_figure(checked, score, out("fig_reliability"))
    print("Figure written to:", fig)


def make_figure(rows, score, stem):
    """Mean r per study, with the .126 and .30 lines. PNG if matplotlib is here."""
    data = sorted(rows, key=lambda d: d["mean_r"])  # largest at the top
    png, svg = stem + ".png", stem + ".svg"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        write_svg(data, score, svg)
        return svg

    labels = [d["reference_short"] for d in data]
    values = [d["mean_r"] for d in data]
    y = list(range(len(data)))

    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.barh(y, values, height=0.72, color=ACCENT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color=INK)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.axvline(PUBLISHED_R, color=SOFT, linestyle="--", linewidth=1.4,
               label="published average, r = .126")
    ax.axvline(RELIABLE_R, color=INK, linestyle="--", linewidth=1.4,
               label='line for "reliable", r = .30')
    for yi, v in zip(y, values):
        ax.text(v + (0.012 if v >= 0 else -0.012), yi, two_dec(v),
                va="center", ha="left" if v >= 0 else "right",
                fontsize=7.5, color=INK,
                bbox=dict(facecolor="#ffffff", edgecolor="none", pad=0.6))
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_xlabel("Mean correlation r between the questions of a study "
                  "(0 = no link, .30 = reliable)", fontsize=9.5, color=INK)
    ax.set_title(f"Inter-question reliability by study "
                 f"({len(data)} studies, {score})",
                 fontsize=13, loc="left", color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", length=0, colors=SOFT)
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def write_svg(data, score, path):
    """Simple SVG version of the figure, for machines without matplotlib."""
    W, LEFT, RIGHT, ROW, TOP, BOTTOM = 1100, 380, 40, 22, 84, 58
    H = TOP + ROW * len(data) + BOTTOM

    def x(v):
        return LEFT + (v - X_MIN) / (X_MAX - X_MIN) * (W - LEFT - RIGHT)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="24" y="34" font-size="20" font-weight="bold" fill="{INK}">'
           f'Inter-question reliability by study ({len(data)} studies, '
           f'{escape(score)})</text>',
           f'<text x="24" y="58" font-size="13" fill="{SOFT}">'
           'Mean correlation r between the questions of a study. '
           'Higher = more reliable.</text>']
    for g in (0.3, 0.6, 0.9):
        out.append(f'<line x1="{x(g):.1f}" y1="{TOP}" x2="{x(g):.1f}" '
                   f'y2="{TOP + ROW * len(data)}" stroke="{GRID}" stroke-width="1"/>')
    for i, d in enumerate(data):
        top = TOP + (len(data) - 1 - i) * ROW + 3
        v = d["mean_r"]
        x0, x1 = min(x(0), x(v)), max(x(0), x(v))
        out.append(f'<rect x="{x0:.1f}" y="{top}" width="{max(x1 - x0, 1):.1f}" '
                   f'height="{ROW - 6}" fill="{ACCENT}"/>')
        tx = x1 + 4 if v >= 0 else x0 - 4
        anchor = "start" if v >= 0 else "end"
        out.append(f'<text x="{tx:.1f}" y="{top + ROW - 8}" font-size="11" '
                   f'fill="{INK}" text-anchor="{anchor}">{two_dec(v)}</text>')
        out.append(f'<text x="{LEFT - 8}" y="{top + ROW - 8}" font-size="11.5" '
                   f'fill="{INK}" text-anchor="end">{escape(d["reference_short"])}</text>')
    y0, y1 = TOP - 8, TOP + ROW * len(data)
    out.append(f'<line x1="{x(0):.1f}" y1="{y0}" x2="{x(0):.1f}" y2="{y1}" '
               f'stroke="{INK}" stroke-width="1.2"/>')
    out.append(f'<line x1="{x(PUBLISHED_R):.1f}" y1="{y0}" x2="{x(PUBLISHED_R):.1f}" '
               f'y2="{y1}" stroke="{SOFT}" stroke-width="1.5" stroke-dasharray="6 5"/>')
    out.append(f'<line x1="{x(RELIABLE_R):.1f}" y1="{y0}" x2="{x(RELIABLE_R):.1f}" '
               f'y2="{y1}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="6 5"/>')
    out.append(f'<text x="24" y="{y1 + 36}" font-size="13" fill="{INK}">'
               'Dashed: published average r = .126 (grey) and line for '
               '&quot;reliable&quot; r = .30 (black).</text>')
    out.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return path


if __name__ == "__main__":
    main()
