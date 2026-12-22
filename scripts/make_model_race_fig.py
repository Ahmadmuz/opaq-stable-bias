#!/usr/bin/env python3
"""Figure for Test 2 (both model races): out/fig_model_race.png.

Shows all 23 models tried on the same rows, features and folds:
  round 1 (model_race.csv): 14 models, incl. the simple logistic model
           and the small neural net
  round 2 (model_race_gbdt.csv): 9 gradient boosted tree models
plus the 2 baselines. One dot per row; the thin line is its 95% range.
Colours: dark green = beats the small neural net by the rule (round 2),
light green = passes the rule against the simple logistic model only,
grey = does not pass, x = baseline.

Run from the project root:

    python3 scripts/make_model_race_fig.py
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK = "#1a1a1d"
SOFT = "#5c5c66"
ACCENT = "#5e774e"
LIGHT = "#a3bf90"
GREY = "#b9b9be"
GRID = "#e5e9e3"
OUT = "out/fig_model_race.png"


def load():
    rows = []
    with open("out/model_race.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "model": r["model"], "kind": r["kind"],
                "auc": float(r["auc"]), "lo": float(r["ci_low"]),
                "hi": float(r["ci_high"]),
                "passes": r["passes_rule"] == "yes", "beats_nn": False,
            })
    with open("out/model_race_gbdt.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] != "model":
                continue  # baselines and references are already in round 1
            rows.append({
                "model": r["model"], "kind": "model",
                "auc": float(r["auc"]), "lo": float(r["ci_low"]),
                "hi": float(r["ci_high"]),
                "passes": r["passes_rule"] == "yes",
                "beats_nn": r["passes_rule_vs_nn"] == "yes",
            })
    return rows


def main():
    rows = load()
    assert len(rows) == 25, len(rows)
    rows.sort(key=lambda r: r["auc"])
    n_models = sum(1 for r in rows if r["kind"] == "model")
    n_nn = sum(1 for r in rows if r["beats_nn"])
    n_pass = sum(1 for r in rows if r["passes"])

    fig, ax = plt.subplots(figsize=(11.5, 10.6))
    for y, r in enumerate(rows):
        a, lo, hi = r["auc"], r["lo"], r["hi"]
        if r["kind"] == "baseline":
            ax.plot(a, y, marker="x", color=INK, markersize=8, zorder=5)
            col, lw, txt = SOFT, 1.2, SOFT
        elif r["beats_nn"]:
            ax.plot(a, y, marker="o", color=ACCENT, markersize=9, zorder=6)
            col, lw, txt = ACCENT, 1.6, ACCENT
        elif r["passes"]:
            ax.plot(a, y, marker="o", color=LIGHT, markersize=7.5, zorder=5)
            col, lw, txt = LIGHT, 1.4, SOFT
        else:
            ax.plot(a, y, marker="o", color=GREY, markersize=6, zorder=4)
            col, lw, txt = GREY, 1.1, SOFT
        ax.plot([lo, hi], [y, y], color=col, linewidth=lw, zorder=3)
        ax.annotate(f"{a:.3f}", (hi, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.4,
                    color=txt)
    ax.axvline(0.50, color=INK, linewidth=0.9, zorder=1)
    ax.axvline(0.55, color=SOFT, linestyle=":", linewidth=1.3, zorder=1)
    ax.axvline(0.60, color=ACCENT, linestyle="--", linewidth=1.4, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["model"] for r in rows], fontsize=8.6, color=INK)
    ax.set_xlim(0.47, 0.70)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("AUC on the test folds  (.50 = coin toss, 1.0 = always right)",
                  color=INK, fontsize=9.5)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=SOFT, labelsize=8.5)

    handles = [
        Line2D([0], [0], marker="o", color=ACCENT, linestyle="none",
               markersize=8, label="beats the neural net by the rule (round 2)"),
        Line2D([0], [0], marker="o", color=LIGHT, linestyle="none",
               markersize=7.5, label="passes the rule vs the simple model only"),
        Line2D([0], [0], marker="o", color=GREY, linestyle="none",
               markersize=6, label="does not pass"),
        Line2D([0], [0], marker="x", color=INK, linestyle="none",
               markersize=8, label="baseline"),
        Line2D([0], [0], color=INK, linewidth=0.9, label=".50: coin toss"),
        Line2D([0], [0], color=SOFT, linestyle=":", linewidth=1.3,
               label=".55: my hope"),
        Line2D([0], [0], color=ACCENT, linestyle="--", linewidth=1.4,
               label=".60: strong result"),
        Line2D([0], [0], color=SOFT, linewidth=1.2,
               label="thin line: 95% range"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8.4, bbox_to_anchor=(0.5, 0.085))
    fig.text(0.01, 0.012,
             f"{n_models} models + 2 baselines. Same 60,343 rows, 57 features and 5 folds by question (score column). "
             "Rule, fixed before the runs: a new model must beat the simple logistic model\n(.537) and have the paired 95% "
             "range for AUC(new) - AUC(one earlier answer, .519) fully above 0. Round 1 (14 models): 2 passed "
             "(logistic with squared terms, .549;\nsmall neural net, .619). Round 2 (9 gradient boosted trees): all 9 passed vs the "
             "simple model; 3 CatBoost models also beat the neural net by the paired rule.\nBest: CatBoost, depth 4, AUC .644 "
             "[.602, .682]; over one earlier answer +.125 [.084, .163]. Round 3 (15 neural-net settings, 8-128 units x 120-600 steps):\n"
             "best 128 units, 600 steps, AUC .647 [.611, .681]; none beats CatBoost by the rule (+.003 [-.012, +.020]). "
             "Most of the gain comes from question facts.",
             fontsize=8.2, color=SOFT)
    fig.suptitle("Day 2 follow-up: 23 models on the same rows, features and folds",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.155, 1, 0.965))
    os.makedirs("out", exist_ok=True)
    fig.savefig(OUT, dpi=150)
    plt.close(fig)
    print(f"wrote {OUT}: {n_models} models, {n_pass} pass vs simple model, "
          f"{n_nn} beat the neural net")


if __name__ == "__main__":
    main()
