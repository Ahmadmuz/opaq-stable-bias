#!/usr/bin/env python3
"""Figure for Test 3 with the best tree model: out/fig_gbdt_by_subset.png.

Shows the AUC of the simple logistic model (Day 2) and CatBoost, depth 4
(best model of the tree round) for the 4 scores (all data) and the 3 study
types (score column), with 95% ranges. Reads
out/model_race_gbdt_by_subset.csv and out/partb_results.csv.

Run from the project root:

    python3 scripts/make_gbdt_subset_fig.py
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK = "#1a1a1d"
SOFT = "#5c5c66"
ACCENT = "#5e774e"
GRID = "#e5e9e3"
SCORES = ("score", "restr_score", "adjustment", "absadjustment")
LABEL = {"score": "score", "restr_score": "restr_score (cut 0-1)",
         "adjustment": "adjustment", "absadjustment": "absadjustment"}
TYPE_ORDER = ("online", "lab", "class")
OUT = "out/fig_gbdt_by_subset.png"


def main():
    with open("out/model_race_gbdt_by_subset.csv", newline="", encoding="utf-8") as f:
        tree = {(r["subset"], r["score"]): r for r in csv.DictReader(f)}
    with open("out/partb_results.csv", newline="", encoding="utf-8") as f:
        lr = {(r["subset"], r["score"]): r for r in csv.DictReader(f)}

    n_groups = len(tree)
    n_pass = sum(1 for r in tree.values() if r["passes_rule"] == "yes")
    n_net = sum(1 for r in tree.values() if r["passes_rule_vs_nn"] == "yes")
    fail_subsets = sorted({r["subset"] for r in tree.values()
                           if r["passes_rule"] != "yes"})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.9), sharey=True)
    panels = [
        (axes[0], [("all", s, LABEL[s]) for s in SCORES],
         "4 scores, all data"),
        (axes[1], [(s, "score", f"{s}\n{lr[(s, 'score')]['questions']} questions\n"
                    f"{int(lr[(s, 'score')]['rows']):,} rows")
                   for s in TYPE_ORDER], "study type (score column)"),
    ]
    for ax, cats, title in panels:
        xs = np.arange(len(cats))
        off = 0.13
        for i, (sub, sc, _label) in enumerate(cats):
            r_lr = lr[(sub, sc)]
            r_tr = tree[(sub, sc)]
            lr_a, lr_lo, lr_hi = (float(r_lr["auc"]), float(r_lr["ci_low"]),
                                  float(r_lr["ci_high"]))
            tr_a, tr_lo, tr_hi = (float(r_tr["auc"]), float(r_tr["ci_low"]),
                                  float(r_tr["ci_high"]))
            ax.errorbar(xs[i] - off, lr_a,
                        yerr=[[lr_a - lr_lo], [lr_hi - lr_a]], fmt="o",
                        color=SOFT, ecolor=SOFT, elinewidth=1.3, capsize=4,
                        markersize=6.5, zorder=3)
            ax.errorbar(xs[i] + off, tr_a,
                        yerr=[[tr_a - tr_lo], [tr_hi - tr_a]], fmt="o",
                        color=ACCENT, ecolor=ACCENT, elinewidth=1.5, capsize=4,
                        markersize=7.5, zorder=4)
            ax.annotate(f"{lr_a:.3f}", (xs[i] - off, lr_hi), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8,
                        color=SOFT)
            ax.annotate(f"{tr_a:.3f}", (xs[i] + off, tr_hi), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=ACCENT)
            if r_tr["passes_rule"] != "yes":
                ax.annotate("rule: no", (xs[i] + off, tr_lo), xytext=(0, -23),
                            textcoords="offset points", ha="center", fontsize=7.5,
                            color=SOFT)
        ax.axhline(0.50, color=INK, linewidth=0.9, zorder=1)
        ax.axhline(0.55, color=SOFT, linestyle=":", linewidth=1.3, zorder=1)
        ax.axhline(0.60, color=ACCENT, linestyle="--", linewidth=1.4, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([c[2] for c in cats], fontsize=8.5, color=INK)
        ax.set_xlim(-0.55, len(cats) - 0.45)
        ax.set_ylim(0.46, 0.80)
        ax.set_yticks(np.arange(0.50, 0.80, 0.05))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=SOFT, labelsize=8.5)
    axes[0].set_ylabel("AUC  (.50 = coin toss, 1.0 = always right)",
                       color=INK, fontsize=9.5)

    handles = [
        Line2D([0], [0], marker="o", color=ACCENT, markersize=7.5,
               linestyle="none", label="CatBoost, depth 4 (new best model)"),
        Line2D([0], [0], marker="o", color=SOFT, markersize=6.5,
               linestyle="none", label="simple logistic model (Day 2)"),
        Line2D([0], [0], color=INK, linewidth=0.9, label=".50: coin toss"),
        Line2D([0], [0], color=SOFT, linestyle=":", linewidth=1.3,
               label=".55: my hope"),
        Line2D([0], [0], color=ACCENT, linestyle="--", linewidth=1.4,
               label=".60: strong result"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=8.3, bbox_to_anchor=(0.5, 0.12))
    fail_txt = ("in " + ", ".join(fail_subsets) + " only" if fail_subsets
                else "nowhere")
    fig.text(0.01, 0.012,
             "Same 60,343 rows, features and 5 folds by question. Whiskers: 95% range from 1,000 bootstrap resamples over questions.\n"
             "Rule: the tree model must beat the simple logistic model in that group and have the paired 95% range for AUC(tree) -\n"
             f"AUC(one earlier answer) fully above 0. It passes in {n_pass} of {n_groups} groups; it fails {fail_txt} (596 rows, 6 questions,\n"
             f"2 studies; the simple model gets .646 to .671 there). Against the neural net by the paired rule it wins in {n_net} of {n_groups} groups.",
             fontsize=8.0, color=SOFT)
    fig.suptitle("Day 2-3: does the answer stay the same? AUC by score and study type",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.185, 1, 0.955))
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(f"wrote {OUT}: passes {n_pass}/{n_groups}, beats net {n_net}/{n_groups}")


if __name__ == "__main__":
    main()
