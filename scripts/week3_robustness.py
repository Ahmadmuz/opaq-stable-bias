#!/usr/bin/env python3
"""Week 3, Test 3: robustness. Does the answer stay the same in other ways?

Uses the Week 1-2 outputs (no new model, no new data):
  * reliability r by study type for each of the 4 scores: join the per-study
    reliability files (out/reliability_by_study*.csv) with experiment_type
    from out/opaq_clean.csv (1 = online, 2 = lab, 3 = class).
  * model AUC from out/partb_results.csv (Week 2, Part B, 5 folds by question).

Writes (out/):
    week3_by_type.csv   reliability r by score x study type (one row per
                        score and study type: studies, mean r, min r, max r)
    week3_table.csv     one row per score and per study type: model AUC,
                        95% CI, one-item AUC, reliability r
    fig_week3.png       bars of model AUC for the 4 scores and the 3 study
                        types, with lines at .50, .55 and .60

Rules: each study counts once (mean of the study r's), as in Week 1; only
the 35 checked studies count (the 5 studies with no shared people stay out).
Run from the project root:

    python3 scripts/week3_robustness.py
"""
import csv
import os

SRC = "out/opaq_clean.csv"
OUT_DIR = "out"
SCORES = ("score", "restr_score", "adjustment", "absadjustment")
SUFFIX = {"score": "", "restr_score": "_restr_score",
          "adjustment": "_adjustment", "absadjustment": "_absadjustment"}
SCORE_LABEL = {"score": "score", "restr_score": "restr_score (cut 0-1)",
               "adjustment": "adjustment", "absadjustment": "absadjustment"}
TYPE_LABEL = {"1": "online", "2": "lab", "3": "class"}
TYPE_ORDER = ("online", "lab", "class")
RELIABLE_R = 0.30
PUBLISHED_R = 0.126

ACCENT = "#5e774e"
INK = "#1a1a1d"
SOFT = "#5c5c66"
GRID = "#e5e9e3"
BAR_BOTTOM = 0.40


def mean(values):
    return sum(values) / len(values)


def read_study_types():
    """reference_short -> study type (online / lab / class)."""
    types = {}
    with open(SRC, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["reference_short"]
            kind = TYPE_LABEL[row["experiment_type"]]
            if key in types:
                assert types[key] == kind, (key, types[key], kind)
            types[key] = kind
    return types


def read_reliability(score):
    """Return (checked, skipped): checked = {study: mean_r}, skipped = set."""
    path = os.path.join(OUT_DIR, "reliability_by_study" + SUFFIX[score] + ".csv")
    checked, skipped = {}, set()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["mean_r"] == "":
                skipped.add(row["reference_short"])
            else:
                checked[row["reference_short"]] = float(row["mean_r"])
    return checked, skipped


def read_partb():
    """(subset, score) -> row of out/partb_results.csv."""
    path = os.path.join(OUT_DIR, "partb_results.csv")
    lookup = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lookup[(row["subset"], row["score"])] = {
                "rows": int(row["rows"]),
                "questions": int(row["questions"]),
                "studies": int(row["studies"]),
                "auc": float(row["auc"]),
                "ci_low": float(row["ci_low"]),
                "ci_high": float(row["ci_high"]),
                "auc_one_item": float(row["auc_one_item"]),
            }
    return lookup


def build():
    types = read_study_types()
    lookup = read_partb()

    rel = {}
    skipped_ref = None
    for sc in SCORES:
        checked, skipped = read_reliability(sc)
        # The same 35 studies are checked for every score.
        assert len(checked) == 35 and len(skipped) == 5, (sc, len(checked), len(skipped))
        assert set(checked) <= set(types), set(checked) - set(types)
        if skipped_ref is None:
            skipped_ref = skipped
        assert skipped == skipped_ref, sc
        rel[sc] = checked

    # Study types: 35 checked studies = 28 online + 5 lab + 2 class.
    checked_studies = set(rel["score"])
    by_type = {t: sorted(s for s in checked_studies if types[s] == t)
               for t in TYPE_ORDER}
    assert [len(by_type[t]) for t in TYPE_ORDER] == [28, 5, 2], \
        [len(by_type[t]) for t in TYPE_ORDER]
    assert all(types[s] == "online" for s in skipped_ref), skipped_ref

    # ---- week3_by_type.csv: r by score x study type --------------------
    by_type_rows = []
    for sc in SCORES:
        for t in TYPE_ORDER:
            vals = [rel[sc][s] for s in by_type[t]]
            by_type_rows.append({
                "score": sc, "study_type": t, "studies": len(vals),
                "mean_r": mean(vals), "min_r": min(vals), "max_r": max(vals),
            })
    by_type_path = os.path.join(OUT_DIR, "week3_by_type.csv")
    with open(by_type_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["score", "study_type", "studies", "mean_r", "min_r", "max_r"])
        for r in by_type_rows:
            w.writerow([r["score"], r["study_type"], r["studies"],
                        f"{r['mean_r']:.3f}", f"{r['min_r']:.3f}",
                        f"{r['max_r']:.3f}"])

    # ---- week3_table.csv: one row per score + one per study type -------
    def table_row(group, kind, p, r_values, notes):
        return {
            "group": group, "kind": kind, "rows": p["rows"],
            "questions": p["questions"], "studies": p["studies"],
            "model_auc": p["auc"], "ci_low": p["ci_low"],
            "ci_high": p["ci_high"], "auc_one_item": p["auc_one_item"],
            "reliability_r": mean(r_values), "r_studies": len(r_values),
            "notes": notes,
        }

    table_rows = []
    for sc in SCORES:
        vals = list(rel[sc].values())
        table_rows.append(
            table_row(sc, "score", lookup[("all", sc)], vals, "all data"))
    for t in TYPE_ORDER:
        p = lookup[(t, "score")]
        vals = [rel["score"][s] for s in by_type[t]]
        notes = ""
        if t == "class":
            notes = ("tentative: small group (2 studies, 6 questions); "
                     f"one earlier answer alone gives {p['auc_one_item']:.3f}")
        table_rows.append(table_row(t, "study_type", p, vals, notes))
    table_rows.append({
        "group": "Field, Mixed", "kind": "study_type", "rows": "",
        "questions": "", "studies": "", "model_auc": "", "ci_low": "",
        "ci_high": "", "auc_one_item": "", "reliability_r": "",
        "r_studies": "", "notes": "no rows in the data",
    })
    table_path = os.path.join(OUT_DIR, "week3_table.csv")
    cols = ["group", "kind", "rows", "questions", "studies", "model_auc",
            "ci_low", "ci_high", "auc_one_item", "reliability_r",
            "r_studies", "notes"]
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in table_rows:
            w.writerow([
                r["group"], r["kind"], r["rows"], r["questions"], r["studies"],
                "" if r["model_auc"] == "" else f"{r['model_auc']:.4f}",
                "" if r["ci_low"] == "" else f"{r['ci_low']:.4f}",
                "" if r["ci_high"] == "" else f"{r['ci_high']:.4f}",
                "" if r["auc_one_item"] == "" else f"{r['auc_one_item']:.4f}",
                "" if r["reliability_r"] == "" else f"{r['reliability_r']:.3f}",
                r["r_studies"], r["notes"],
            ])

    # ---- text report ----------------------------------------------------
    lines = ["Week 3, Test 3 - robustness: the same check in other ways",
             "",
             "MODEL AUC (Week 2, Part B) and RELIABILITY r (Week 1 check)"]
    lines.append(f"  {'group':<28} {'AUC [95% CI]':<22} {'one-item':<9} r")
    for r in table_rows:
        if r["kind"] == "score":
            lines.append(
                f"  {r['group']:<28} {r['model_auc']:.3f} "
                f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]   "
                f"{r['auc_one_item']:.3f}     {r['reliability_r']:.3f}")
    for r in table_rows:
        if r["kind"] == "study_type" and r["rows"] != "":
            lines.append(
                f"  {r['group']:<28} {r['model_auc']:.3f} "
                f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]   "
                f"{r['auc_one_item']:.3f}     {r['reliability_r']:.3f}"
                + ("  (tentative)" if r["group"] == "class" else ""))
    lines.append("  Field, Mixed                 no rows in the data")
    lines += [
        "",
        "RELIABILITY r BY SCORE AND STUDY TYPE (mean of the study r's)",
        f"  {'score':<14} {'online':>8} {'lab':>8} {'class':>8}   studies (on/lab/cls)",
    ]
    by_key = {(r["score"], r["study_type"]): r for r in by_type_rows}
    counts = " / ".join(str(len(by_type[t])) for t in TYPE_ORDER)
    for sc in SCORES:
        cells = [f"{by_key[(sc, t)]['mean_r']:.3f}" for t in TYPE_ORDER]
        lines.append(f"  {sc:<14} {cells[0]:>8} {cells[1]:>8} {cells[2]:>8}"
                     f"   {counts}")
    above_r = [sc for sc in SCORES if mean(rel[sc].values()) >= RELIABLE_R]
    cells60 = [(t, sc, lookup[(t, sc)]["auc"]) for t in TYPE_ORDER
               for sc in SCORES if lookup[(t, sc)]["auc"] >= 0.60]
    lines += [
        "",
        f"  Scores with average r at or above {RELIABLE_R:.2f}: "
        + (", ".join(above_r) if above_r else "none"),
        "  Study type x score cells with AUC at or above 0.60: "
        + (", ".join(f"{t} x {sc} = {a:.3f}" for t, sc, a in cells60)
           if cells60 else "none"),
        f"  Scores at or above the published r = {PUBLISHED_R:.3f}: "
        + ", ".join(f"{sc} {mean(rel[sc].values()):.3f}" for sc in SCORES
                    if mean(rel[sc].values()) >= PUBLISHED_R),
        "",
        "Note: r uses all 69,034 rows (outliers kept; a pair needs 10 shared",
        "people). AUC uses the 60,343 kept rows (181 outliers dropped; people",
        "with 2 or more scored questions). Field and mixed have no rows.",
        "Class is tentative: 596 rows, 6 questions, 2 studies.",
    ]
    text = "\n".join(lines) + "\n"
    print(text)

    # ---- figure ---------------------------------------------------------
    row_by_key = {(r["kind"], r["group"]): r for r in table_rows}
    score_rows = [row_by_key[("score", sc)] for sc in SCORES]
    type_rows = [row_by_key[("study_type", t)] for t in TYPE_ORDER]
    fig_path = os.path.join(OUT_DIR, "fig_week3.png")
    try:
        fig = make_figure(score_rows, type_rows, fig_path)
        print("Figure:", fig)
    except ImportError as e:
        print(f"Figure not drawn: missing module {e.name!r}")
    print(f"wrote {table_path} and {by_type_path}")


def make_figure(score_rows, type_rows, path):
    """Bars of model AUC by score and by study type, lines at .50/.55/.60."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.7), sharey=True)
    panels = [
        (axes[0], score_rows,
         [SCORE_LABEL[r["group"]] for r in score_rows], "4 scores, all data"),
        (axes[1], type_rows,
         [f"{r['group']}\n{r['questions']} questions, {r['rows']:,} rows"
          for r in type_rows], "study type (score column)"),
    ]
    for ax, rows, labels, title in panels:
        xs = np.arange(len(rows))
        aucs = [r["model_auc"] for r in rows]
        lows = [r["model_auc"] - r["ci_low"] for r in rows]
        highs = [r["ci_high"] - r["model_auc"] for r in rows]
        colors = [ACCENT] * len(rows)
        hatches = [""] * len(rows)
        if title.startswith("study type"):
            colors[-1] = "#8a9a80"   # class: lighter (small group)
            hatches[-1] = "//"
        bars = ax.bar(xs, [a - BAR_BOTTOM for a in aucs], bottom=BAR_BOTTOM,
                      width=0.56, color=colors, edgecolor="white", zorder=2)
        for bar, h in zip(bars, hatches):
            bar.set_hatch(h)
        ax.errorbar(xs, aucs, yerr=[lows, highs], fmt="none", ecolor=INK,
                    elinewidth=1.4, capsize=5, zorder=3)
        for i, r in enumerate(rows):
            star = "*" if r["group"] == "class" else ""
            ax.annotate(f"{r['model_auc']:.3f}{star}", (xs[i], r["ci_high"]),
                        xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=9.5, color=INK)
        ax.axhline(0.50, color=INK, linewidth=0.9, zorder=1)
        ax.axhline(0.55, color=SOFT, linestyle=":", linewidth=1.3, zorder=1)
        ax.axhline(0.60, color=ACCENT, linestyle="--", linewidth=1.4, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.5, color=INK)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.set_ylim(BAR_BOTTOM, 0.80)
        ax.set_yticks(np.arange(0.40, 0.81, 0.05))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=SOFT, labelsize=8.5)
    axes[0].set_ylabel("AUC  (bars start at 0.40; 0.50 = coin toss)",
                       color=INK, fontsize=9.5)
    handles = [
        Line2D([0], [0], color=INK, linewidth=0.9, label=".50: coin toss"),
        Line2D([0], [0], color=SOFT, linestyle=":", linewidth=1.3,
               label=".55: my hope"),
        Line2D([0], [0], color=ACCENT, linestyle="--", linewidth=1.4,
               label=".60: strong result"),
        Line2D([0], [0], color=INK, marker="|", linestyle="none",
               markersize=10, label="whiskers: 95% range"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.06))
    fig.text(0.01, 0.02,
             "* class is small: 2 studies and 6 questions; one earlier answer "
             "alone gives .621 there. Treat class as tentative.",
             fontsize=8.5, color=SOFT)
    fig.suptitle("Week 3, Test 3: does the model AUC stay the same in other ways?",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    build()
