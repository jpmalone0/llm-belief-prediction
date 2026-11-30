#!/usr/bin/env python3
"""Figures 2 and 3: macro F1 by category and condition, by domain type.

Replaces the stacked bar figures. For each category, a horizontal lollipop
shows the macro F1 of every prompt condition, and a tick marks the
majority-stance baseline. Categories are split by a fixed classification
(IDENTITY_LINKED / OTHER) defined before plotting, not by the results:
Figure 2 shows identity-linked domains and Figure 3 the other domains. Each
figure has two panels side by side, (a) the mean of the individual models and
(b) the majority-vote ensemble, sharing the category labels and order (by
number of test beliefs). Each starts with a pooled row over its categories.

Figures are drawn at their printed size (6.5 in wide, 8 pt text), so LaTeX
includes them without scaling. They show point estimates only; the paired
user-level bootstrap (best condition with prior stances vs. baseline) is
written to the CSVs but does not affect the figures.

Outputs: fig2_category_identity_linked.pdf, fig3_category_other.pdf,
and category_dotplot_{mean,ensemble}.csv with every number drawn.

Usage:
    python models/generate_figs/category_dotplot_fig.py
        [--results-dir DIR] [--split FILE] [--out-dir DIR]
        [--n-boot 10000] [--seed 42] [--correction none|holm] [--plot-only]
"""
import argparse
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

from libs.baseline import load_split, majority_stance_predictions
from libs.bootstrap import holm_adjust, observed_score, paired_cluster_bootstrap
from libs.config_loader import load_config
from libs.results_loader import CONDITIONS, load_predictions
from libs.domains import IDENTITY_LINKED, OTHER
from libs.figstyle import CONDITION_STYLE, RC_PARAMS

STANCE_CONDITIONS = ["context_beliefs", "beliefs_demographics"]
OVERALL = "__overall__"               # all test beliefs; CSV only, not plotted
# Pooled rows: every test belief in a panel's categories, shown atop that panel.
POOLED = {"identity_linked": "__all_identity_linked__", "other": "__all_other__"}
SUMMARY_ROWS = {OVERALL, *POOLED.values()}

STYLE = CONDITION_STYLE
CATEGORY_LABELS = {OVERALL: "Overall", POOLED["identity_linked"]: "All",
                   POOLED["other"]: "All", "Places-Travel": "Places/Travel"}
CHANCE = 0.5          # stems start here: roughly the macro F1 of random guessing
XLIM = (0.30, 0.75)   # shared by both figures so they can be compared directly
SHOW_COUNTS = True    # append the number of test beliefs to each category label
# Domain classification: see libs/domains.py.
FIGURES = (  # (domain group, output file stem, figure title)
    ("identity_linked", "fig2_category_identity_linked", "Macro F1 by Category: Identity-Linked Domains"),
    ("other", "fig3_category_other", "Macro F1 by Category: Other Domains"),
)
AGG_TITLES = {"mean": "Mean of Models", "ensemble": "Majority-Vote Ensemble"}
PANEL_LABEL_FONT = {"family": "Times New Roman", "weight": "bold", "size": 10}  # as figquilt
BASELINE_STYLE = {"color": "black", "linewidth": 0.6, "label": "Majority-stance baseline"}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyze(test: pd.DataFrame, preds: dict, n_boot: int, seed: int, correction: str) -> pd.DataFrame:
    is_agree = (test["label"] == "agree").to_numpy()
    baseline = test["pred"].to_numpy(dtype=float)
    users = test["username"].to_numpy()
    categories = test["category"].astype(str).str.strip().to_numpy()

    groups = [(OVERALL, np.ones(len(test), dtype=bool)),
              (POOLED["identity_linked"], np.isin(categories, list(IDENTITY_LINKED))),
              (POOLED["other"], np.isin(categories, list(OTHER)))]
    groups += [(c, categories == c) for c in sorted(set(categories))]

    rows = []
    for name, mask in groups:
        row = {"category": name, "n": int(mask.sum()), "n_users": int(len(set(users[mask])))}
        for cond in CONDITIONS:
            row[f"f1_{cond}"] = observed_score(is_agree[mask], preds[cond][mask])
        row["f1_baseline"] = observed_score(is_agree[mask], baseline[mask])

        best = max(STANCE_CONDITIONS, key=lambda c: row[f"f1_{c}"])
        test_result = paired_cluster_bootstrap(
            is_agree[mask], users[mask], preds[best][mask], baseline[mask],
            n_boot=n_boot, seed=seed,
        )
        row.update({
            "best_stance_condition": best,
            "diff_vs_baseline": test_result["diff"],
            "ci_low": test_result["ci_low"],
            "ci_high": test_result["ci_high"],
            "p": test_result["p"],
        })
        rows.append(row)

    out = pd.DataFrame(rows)
    is_cat = ~out["category"].isin(SUMMARY_ROWS)
    out["p_holm"] = np.nan
    out.loc[is_cat, "p_holm"] = holm_adjust(out.loc[is_cat, "p"])
    if correction == "holm":
        out["beats_baseline"] = (out["diff_vs_baseline"] > 0) & (out["p_holm"] < 0.05)
        out.loc[~is_cat, "beats_baseline"] = out.loc[~is_cat, "ci_low"] > 0
    else:
        out["beats_baseline"] = out["ci_low"] > 0
    scores = out[[f"f1_{c}" for c in CONDITIONS]]
    out["best_overall_condition"] = scores.idxmax(axis=1).str[3:]
    out["any_above_baseline"] = scores.max(axis=1) > out["f1_baseline"]
    out["domain_group"] = out["category"].map(domain_group)
    return out


def domain_group(category: str) -> str:
    """Panel for a category or pooled row; the all-categories row has no panel."""
    if category == OVERALL:
        return "none"
    if category == POOLED["identity_linked"] or category in IDENTITY_LINKED:
        return "identity_linked"
    if category == POOLED["other"] or category in OTHER:
        return "other"
    raise ValueError(f"Category {category!r} is not in IDENTITY_LINKED or OTHER")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def category_label(row) -> str:
    name = CATEGORY_LABELS.get(row["category"], row["category"])
    # The count goes on a second line, which keeps the label column narrow.
    return f"{name}\n({row['n']:,})" if SHOW_COUNTS else name


def panel_order(df: pd.DataFrame) -> pd.DataFrame:
    """Summary rows first, then categories by number of test beliefs (largest first)."""
    df = df.assign(_summary=df["category"].isin(SUMMARY_ROWS))
    return df.sort_values(["_summary", "n"], ascending=[False, False], kind="stable")


def draw_panel(ax, df: pd.DataFrame, title: str, show_labels: bool) -> None:
    """Lollipops for one aggregation; rows of df are already in plot order."""
    offsets = np.linspace(0.27, -0.27, len(CONDITIONS))
    for i, (_, row) in enumerate(df.iterrows()):
        y0 = -i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="0.96", zorder=0, linewidth=0)
        for cond, dy in zip(CONDITIONS, offsets):
            s = STYLE[cond]
            x = row[f"f1_{cond}"]
            stem = "0.65" if cond == "beliefs_demographics" else s["color"]  # lightgrey is too faint
            ax.plot([CHANCE, x], [y0 + dy] * 2, color=stem, linewidth=0.8, zorder=1)
            ax.plot(x, y0 + dy, marker=s["marker"], markersize=3.2, color=s["color"],
                    markeredgecolor="black", markeredgewidth=0.4, linestyle="none", zorder=2)
        # Majority-stance baseline: a tick spanning the category's row, drawn
        # under the stems and markers (above the row shading).
        b = row["f1_baseline"]
        ax.plot([b, b], [y0 - 0.42, y0 + 0.42], color=BASELINE_STYLE["color"],
                linewidth=BASELINE_STYLE["linewidth"], solid_capstyle="butt", zorder=0.5)
    if df["category"].isin(SUMMARY_ROWS).any():
        ax.axhline(-0.5, color="black", linewidth=0.5)

    ax.set_yticks(-np.arange(len(df)))
    ax.set_yticklabels([category_label(r) for _, r in df.iterrows()] if show_labels else [])
    ax.set_ylim(-len(df) + 0.5, 0.5)
    ax.set_xlim(*XLIM)
    ax.set_xticks(np.arange(0.3, 0.75, 0.1))
    ax.set_xlabel("Macro F1 score")
    ax.axvline(CHANCE, color="black", linewidth=0.6)
    ax.set_title(title, fontsize=8, pad=6, loc="center")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def label_column_width(fig, df: pd.DataFrame) -> float:
    """Width in inches of the widest category label, as rendered at the current font."""
    renderer = fig.canvas.get_renderer()
    widths = []
    for _, r in df.iterrows():
        t = fig.text(0, 0, category_label(r), fontsize=plt.rcParams["font.size"])
        widths.append(t.get_window_extent(renderer).width / fig.dpi)
        t.remove()
    return max(widths)


def plot_figure(results: dict, group: str, title: str, out_path: Path) -> None:
    """Mean (a) and ensemble (b) side by side for one domain group."""
    plt.rcParams.update(RC_PARAMS)
    frames = {agg: df[df["domain_group"] == group] for agg, df in results.items()}
    for agg, df in frames.items():
        scores = df[[f"f1_{c}" for c in CONDITIONS]]
        if scores.min().min() < XLIM[0] or scores.max().max() > XLIM[1]:
            raise ValueError(f"{agg} scores fall outside XLIM {XLIM}; widen it")
    # One row order for both panels: summary row, then categories by size.
    order = panel_order(frames["mean"])["category"].tolist()
    frames = {agg: df.set_index("category").loc[order].reset_index() for agg, df in frames.items()}

    # Printed size: 6.5 in text width; inches for every margin. The label column
    # is as wide as the longest category label in either figure, so the labels sit
    # flush with the page's text margin and the plots get the remaining width.
    width, gap, right, bottom, top, row = 6.5, 0.18, 0.08, 0.42, 0.95, 0.3
    n_rows = len(order)
    height = bottom + row * n_rows + top
    fig = plt.figure(figsize=(width, height))
    # Sized from every category in both figures, so Figures 2 and 3 match exactly.
    left = label_column_width(fig, results["mean"]) + 0.1   # + tick padding
    ax_w = (width - left - gap - right) / 2
    for k, agg in enumerate(("mean", "ensemble")):
        x0 = left + k * (ax_w + gap)
        ax = fig.add_axes([x0 / width, bottom / height, ax_w / width, row * n_rows / height])
        draw_panel(ax, frames[agg], AGG_TITLES[agg], show_labels=(k == 0))
        label_x = (x0 - 0.12) / width   # just left of each plot's left border
        fig.text(label_x, (bottom + row * n_rows + 0.22) / height, "ab"[k],
                 fontdict=PANEL_LABEL_FONT, va="bottom")

    handles = [Line2D([], [], marker=STYLE[c]["marker"], color=STYLE[c]["color"],
                      markeredgecolor="black", markeredgewidth=0.4, markersize=4.5,
                      linewidth=0.8, label=STYLE[c]["label"]) for c in CONDITIONS]
    handles.append(Line2D([], [], marker="|", markersize=8, linestyle="none",
                          color=BASELINE_STYLE["color"],
                          markeredgewidth=BASELINE_STYLE["linewidth"],
                          label=BASELINE_STYLE["label"]))
    # Title and legend are centered over the two plots, not the whole figure.
    plots_center = (left + (width - right)) / 2 / width
    legend_y = 1 - 0.38 / height
    legend = fig.legend(handles=handles, loc="center", ncol=5, frameon=False,
                        bbox_to_anchor=(plots_center, legend_y),
                        handletextpad=0.4, columnspacing=1.0)
    # If centering over the plots pushes the legend past the figure's right edge,
    # shift it left just enough to fit.
    legend_w = legend.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    max_center = (width - right - legend_w / 2) / width
    if plots_center > max_center:
        legend.set_bbox_to_anchor((max_center, legend_y), transform=fig.transFigure)
    fig.suptitle(title, fontsize=8, x=plots_center, y=1 - 0.12 / height, va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
def summarize(results: pd.DataFrame, agg: str) -> None:
    print(f"\n=== {agg}: best stance condition vs. majority-stance baseline ===")
    print(f"{'Category':<16}{'n':>6}{'users':>6}{'best':>7}{'base':>7}{'diff':>7}"
          f"{'95% CI':>17}{'p':>7}{'p_holm':>8}  beats")
    for _, r in panel_order(results).iterrows():
        best = r[f"f1_{r['best_stance_condition']}"]
        print(f"{CATEGORY_LABELS.get(r['category'], r['category']):<16}{r['n']:>6}{r['n_users']:>6}"
              f"{best:>7.3f}{r['f1_baseline']:>7.3f}{r['diff_vs_baseline']:>+7.3f}"
              f"  [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]{r['p']:>7.3f}"
              f"{r['p_holm']:>8.3f}  {'yes' if r['beats_baseline'] else 'no'}")
    is_cat = ~results["category"].isin(SUMMARY_ROWS)
    n_cat = is_cat.sum()
    n_yes = (results["beats_baseline"] & is_cat).sum()
    print(f"Categories beating the baseline (bootstrap, CSV only): {n_yes}/{n_cat}")
    for group, _, _ in FIGURES:
        in_group = is_cat & (results["domain_group"] == group)
        beats = (in_group & results["beats_baseline"]).sum()
        above = (in_group & results["any_above_baseline"]).sum()
        print(f"  {group}: {in_group.sum()} categories; any condition above baseline "
              f"{above}; beat baseline (bootstrap) {beats}")


def main():
    config = load_config(project_root / "workflow" / "config.yaml")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path(config["results_directory"]))
    parser.add_argument("--split", type=Path,
                        default=project_root / "data" / "derived" / "ablation_split.pkl")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="defaults to <results-dir>/figures")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--correction", choices=["none", "holm"], default="none")
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw from the saved CSVs without rerunning the bootstrap (fast; for layout changes)")
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.plot_only:
        for agg in ("mean", "ensemble"):
            results[agg] = pd.read_csv(out_dir / f"category_dotplot_{agg}.csv")
    else:
        test = majority_stance_predictions(load_split(args.split))
        for agg in ("mean", "ensemble"):
            preds = load_predictions(args.results_dir, config["models"], agg, test)
            results[agg] = analyze(test, preds, args.n_boot, args.seed, args.correction)
            csv = out_dir / f"category_dotplot_{agg}.csv"
            results[agg].to_csv(csv, index=False)
            summarize(results[agg], agg)
            print(f"Saved {csv}")
    for group, suffix, title in FIGURES:
        path = out_dir / f"{suffix}.pdf"
        plot_figure(results, group, title, path)
        print(f"Saved {path}")

if __name__ == "__main__":
    main()
