#!/usr/bin/env python3
"""Macro F1 by number of context beliefs, for each model and the mean of models.

Small multiples: one panel for the mean of the nine models, then one panel
per model. Each panel shows macro F1 in the blind condition (a reference for
how predictable each group of users is without context) and in the two
conditions that include prior stances.

Bins double in width (3-4, 5-8, ..., 129+): most of the change happens below
about 30 context beliefs, while half of all test rows come from users with
more than 30, so the tail is compressed rather than dropped. Every user has
at least 3 context beliefs.

The count is the number of context beliefs the model actually saw, parsed
from the stored list in each result file (the earlier version counted commas,
which miscounted about 73% of rows because belief statements contain commas).
Blind rows are binned by the context-beliefs condition's count for the same
row.

Outputs f1_vs_num_context_beliefs_models.pdf and .csv in the figures folder.

Usage:
    python models/generate_figs/f1_vs_context_bels_models_fig.py
        [--results-dir DIR] [--split FILE] [--out-dir DIR]
"""
import argparse
import ast
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from libs.baseline import load_split
from libs.bootstrap import observed_score
from libs.config_loader import load_config
from libs.figstyle import (CONDITION_STYLE, LINE_COLOR_OVERRIDE, MODEL_LABELS, RC_PARAMS,
                           SAVE_KW, TITLE_KW)
from libs.results_loader import load_predictions

PLOT_CONDITIONS = ["blind", "context_beliefs", "beliefs_demographics"]
BIN_EDGES = [2, 4, 8, 16, 32, 64, 128, np.inf]   # bins are (lo, hi]
BIN_LABELS = ["3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129+"]  # cmr10 has no en dash
MEAN = "Mean of models"
YLIM = (0.40, 0.70)


def context_counts(results_dir: Path, model: str, cond: str) -> np.ndarray:
    """Number of context beliefs each test row's prompt contained."""
    col = pd.read_csv(results_dir / model / f"{model}_{cond}.csv", usecols=["context_beliefs"])
    return col["context_beliefs"].fillna("[]").map(lambda x: len(ast.literal_eval(x))).to_numpy()


def compute(test: pd.DataFrame, results_dir: Path, models: list) -> pd.DataFrame:
    is_agree = (test["label"] == "agree").to_numpy()
    preds = load_predictions(results_dir, models, "mean", test)   # (n_rows, n_models)

    # Counts are identical across models within a condition; check, then use one.
    counts = {}
    for cond in ("context_beliefs", "beliefs_demographics"):
        per_model = [context_counts(results_dir, m, cond) for m in models]
        if any((c != per_model[0]).any() for c in per_model[1:]):
            raise ValueError(f"Context-belief counts differ across models in {cond}")
        counts[cond] = per_model[0]
    counts["blind"] = counts["context_beliefs"]

    users = test["username"].to_numpy()
    rows = []
    for cond in PLOT_CONDITIONS:
        bins = pd.cut(counts[cond], bins=BIN_EDGES, labels=BIN_LABELS)
        for label in BIN_LABELS:
            mask = np.asarray(bins == label)
            for j, model in enumerate(models + [MEAN]):
                p = preds[cond][mask] if model == MEAN else preds[cond][mask][:, [j]]
                rows.append({"model": model, "condition": cond, "bin": label,
                             "n_rows": int(mask.sum()), "n_users": len(set(users[mask])),
                             "macro_f1": observed_score(is_agree[mask], p)})
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame, models: list, out_path: Path) -> None:
    lo, hi = results["macro_f1"].min(), results["macro_f1"].max()
    if lo < YLIM[0] or hi > YLIM[1]:
        raise ValueError(f"Macro F1 spans [{lo:.3f}, {hi:.3f}], outside YLIM {YLIM}")

    plt.rcParams.update(RC_PARAMS)
    panels = [MEAN] + models
    fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.6), sharex=True, sharey=True)
    x = np.arange(len(BIN_LABELS))
    for ax, model in zip(axes.flat, panels):
        for cond in PLOT_CONDITIONS:
            s = CONDITION_STYLE[cond]
            y = (results[(results["model"] == model) & (results["condition"] == cond)]
                 .set_index("bin").reindex(BIN_LABELS)["macro_f1"])
            ax.plot(x, y, color=LINE_COLOR_OVERRIDE.get(cond, s["color"]), linewidth=0.8,
                    marker=s["marker"], markersize=2.8, markerfacecolor=s["color"],
                    markeredgecolor="black", markeredgewidth=0.3)
        title = model if model == MEAN else MODEL_LABELS.get(model, model)
        ax.set_title(title, fontsize=TITLE_KW["fontsize"], loc="center", pad=4)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[-1]:
        ax.set_xticks(x)
        ax.set_xticklabels(BIN_LABELS, rotation=90)
    axes[0, 0].set_ylim(*YLIM)
    fig.supxlabel("Number of context beliefs", fontsize=8)
    fig.supylabel("Macro F1 score", fontsize=8)

    handles = [Line2D([], [], color=LINE_COLOR_OVERRIDE.get(c, CONDITION_STYLE[c]["color"]),
                      linewidth=0.8, marker=CONDITION_STYLE[c]["marker"], markersize=4,
                      markerfacecolor=CONDITION_STYLE[c]["color"], markeredgecolor="black",
                      markeredgewidth=0.3, label=CONDITION_STYLE[c]["label"])
               for c in PLOT_CONDITIONS]
    # Reserve the top of the figure for the title and legend, above the
    # two-line panel titles.
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.legend(handles=handles, loc="center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.89))
    fig.suptitle("Macro F1 vs Number of Context Beliefs by Model",
                 fontsize=TITLE_KW["fontsize"], y=0.96)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, **SAVE_KW)
    plt.close(fig)


def main():
    config = load_config(project_root / "workflow" / "config.yaml")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path(config["results_directory"]))
    parser.add_argument("--split", type=Path,
                        default=project_root / "data" / "derived" / "ablation_split.pkl")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="defaults to <results-dir>/figures")
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(args.split)
    test = split[split["belief_type"] == "test"].reset_index(drop=True)
    models = config["models"]

    results = compute(test, args.results_dir, models)
    results.to_csv(out_dir / "f1_vs_num_context_beliefs_models.csv", index=False)
    plot(results, models, out_dir / "f1_vs_num_context_beliefs_models.pdf")

    mean = results[results["model"] == MEAN].pivot(index="bin", columns="condition",
                                                   values="macro_f1").reindex(BIN_LABELS)
    n = results[(results["model"] == MEAN) & (results["condition"] == "context_beliefs")]
    mean["rows"] = n.set_index("bin")["n_rows"]
    mean["users"] = n.set_index("bin")["n_users"]
    print("Mean of models, by number of context beliefs:")
    print(mean[["rows", "users"] + PLOT_CONDITIONS].round(3).to_string())
    print(f"Saved {out_dir / 'f1_vs_num_context_beliefs_models.pdf'} and .csv")


if __name__ == "__main__":
    main()
