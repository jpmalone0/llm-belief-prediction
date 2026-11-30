#!/usr/bin/env python3
"""Figure 4: macro F1 gain between successive prompt conditions, by category.

For each category, three comparisons are tested:
    demographics         over blind
    context beliefs      over demographics
    beliefs+demographics over context beliefs

Each point is the observed difference in macro F1 on the full sample. The
error bar is a 95% percentile interval from a paired bootstrap that resamples
users (libs/bootstrap.py), so both conditions are scored on the same draw and
all of a user's beliefs stay together. Black points have intervals that
exclude zero; gray points do not. No correction for multiple comparisons.

Replaces mean_statistical_significance.py and
ensemble_statistical_significance.py, which resampled individual beliefs,
used no random seed and plotted the mean of the bootstrap distribution
instead of the observed difference.

The figure is one matplotlib figure at its printed size (6.5 in wide, 8 pt
text): rows are the mean of models and the majority vote, columns are the
three comparisons, and category names appear once on the left.

Outputs fig4_condition_gains.pdf and <agg>_ablation_results.csv (mean and
ensemble) with every number plotted.

Usage:
    python models/generate_figs/ablation_significance_fig.py
        [--results-dir DIR] [--split FILE] [--out-dir DIR]
        [--n-boot 10000] [--seed 42] [--plot-only]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from libs.baseline import load_split
from libs.bootstrap import paired_cluster_bootstrap
from libs.config_loader import load_config
from libs.domains import IDENTITY_LINKED, OTHER
from libs.figstyle import RC_PARAMS
from libs.results_loader import load_predictions

OVERALL = "__overall__"
AGG_TITLES = {"mean": "Mean of Models", "ensemble": "Majority-Vote Ensemble"}
CATEGORY_LABELS = {"Places-Travel": "Places/Travel"}
PANEL_LABEL_FONT = {"family": "Times New Roman", "weight": "bold", "size": 10}
# How the identity-linked / other divider is drawn: "solid" (black line across each
# panel), "dashed" (thin gray dashes across each panel), "faint" (light solid line
# across each panel) or "axis" (short dash in the label column only).
DIVIDER = "dashed"
# (id, condition A, condition B, column title, x limits, x ticks): gain of A over B.
COMPARISONS = [
    ("demo_vs_blind", "demographics", "blind",
     "Demographics\nover Blind", (-0.31, 0.31), [-0.2, 0, 0.2]),
    ("ctx_vs_demo", "context_beliefs", "demographics",
     "Context Beliefs\nover Demographics", (-0.31, 0.45), [-0.2, 0, 0.2, 0.4]),
    ("syn_vs_ctx", "beliefs_demographics", "context_beliefs",
     "Beliefs + Demographics\nover Context Beliefs", (-0.25, 0.25), [-0.2, 0, 0.2]),
]


def analyze(test: pd.DataFrame, preds: dict, n_boot: int, seed: int) -> pd.DataFrame:
    is_agree = (test["label"] == "agree").to_numpy()
    users = test["username"].to_numpy()
    categories = test["category"].astype(str).str.strip().to_numpy()

    # Largest categories first, as in the original figure; Overall only in the CSV.
    order = pd.Series(categories).value_counts().index.tolist()
    groups = [(OVERALL, np.ones(len(test), dtype=bool))] + [(c, categories == c) for c in order]

    rows = []
    for name, mask in groups:
        for suffix, cond_a, cond_b, *_ in COMPARISONS:
            r = paired_cluster_bootstrap(is_agree[mask], users[mask],
                                         preds[cond_a][mask], preds[cond_b][mask],
                                         n_boot=n_boot, seed=seed)
            rows.append({
                "category": name, "comparison": suffix, "n": int(mask.sum()),
                "n_users": r["n_clusters"], "f1_a": r["score_a"], "f1_b": r["score_b"],
                "diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                "p": r["p"], "significant": not (r["ci_low"] <= 0 <= r["ci_high"]),
            })
    return pd.DataFrame(rows)


def draw_divider(ax, y: float, first_column: bool) -> None:
    """Separate identity-linked from other categories (style set by DIVIDER)."""
    if DIVIDER == "solid":
        ax.axhline(y, color="black", linewidth=0.5)
    elif DIVIDER == "dashed":
        ax.axhline(y, color="0.5", linewidth=0.5, linestyle=(0, (3, 3)))
    elif DIVIDER == "faint":
        ax.axhline(y, color="black", linewidth=0.5, alpha=0.25)
    elif DIVIDER == "axis" and first_column:
        # A short dash across the category-label column, left of the y axis.
        ax.plot([-0.55, -0.02], [y, y], transform=ax.get_yaxis_transform(),
                color="black", linewidth=0.5, clip_on=False)


def plot_figure(results: dict, out_path: Path) -> None:
    """Rows: mean, ensemble. Columns: the three comparisons. Labels once on the left."""
    plt.rcParams.update(RC_PARAMS)
    # Identity-linked domains first, then the others (as in Figures 2-3); each
    # group by number of test beliefs, largest first. A line separates the groups.
    sizes = results["mean"].drop_duplicates("category").set_index("category")["n"]
    groups = [sorted(g, key=lambda c: -sizes[c]) for g in (IDENTITY_LINKED, OTHER)]
    unknown = set(sizes.index) - {OVERALL} - IDENTITY_LINKED - OTHER
    if unknown:
        raise ValueError(f"Categories missing from libs/domains.py: {sorted(unknown)}")
    order = groups[0] + groups[1]
    width, left, gap, right = 6.5, 1.05, 0.15, 0.1
    top, row_gap, bottom, row = 0.45, 0.3, 0.34, 0.11
    panel_h = row * len(order)
    height = top + 2 * panel_h + row_gap + bottom
    ax_w = (width - left - 2 * gap - right) / 3

    for r, agg in enumerate(("mean", "ensemble")):
        y0 = bottom + (1 - r) * (panel_h + row_gap)
        df_all = results[agg].set_index(["comparison", "category"])
        fig_y = (y0 + panel_h / 2) / height
        if r == 0:
            fig = plt.figure(figsize=(width, height))
        fig.text(0.08 / width, fig_y, AGG_TITLES[agg], rotation=90, ha="center", va="center")
        for c, (cid, _, _, title, x_limits, ticks) in enumerate(COMPARISONS):
            x0 = left + c * (ax_w + gap)
            ax = fig.add_axes([x0 / width, y0 / height, ax_w / width, panel_h / height])
            df = df_all.loc[cid].loc[order]
            lo, hi = df["ci_low"].min(), df["ci_high"].max()
            if lo < x_limits[0] or hi > x_limits[1]:
                raise ValueError(f"{agg}/{cid}: intervals span [{lo:.3f}, {hi:.3f}], "
                                 f"outside x limits {x_limits}; widen them")
            for i, (_, d) in enumerate(df.iterrows()):
                color = "black" if d["significant"] else "gray"
                ax.errorbar(d["diff"], i, xerr=[[d["diff"] - d["ci_low"]], [d["ci_high"] - d["diff"]]],
                            fmt="o", color=color, capsize=0, elinewidth=0.6, markersize=2.5)
            ax.axvline(0, color="black", linewidth=0.5)
            draw_divider(ax, len(groups[0]) - 0.5, first_column=(c == 0))
            ax.grid(axis="x", linestyle=":", alpha=0.3)
            ax.set_xlim(x_limits)
            ax.set_xticks(ticks)
            ax.set_ylim(len(order) - 0.5, -0.5)
            ax.set_yticks(np.arange(len(order)))
            ax.set_yticklabels([CATEGORY_LABELS.get(o, o) for o in order] if c == 0 else [])
            ax.tick_params(axis="y", length=2 if c == 0 else 0)
            if r == 0:
                ax.set_title(title, fontsize=8, pad=6)
                ax.tick_params(axis="x", labelbottom=False)  # same x range as the panel below
            else:
                ax.set_xlabel(r"$\Delta$ Macro F1")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.text((x0 - 0.1) / width, (y0 + panel_h + 0.06) / height, "abcdef"[3 * r + c],
                     fontdict=PANEL_LABEL_FONT, va="bottom")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)


def summarize(results: pd.DataFrame, agg: str) -> None:
    print(f"\n=== {agg}: observed gain [95% CI], * = interval excludes zero ===")
    print(f"{'Category':<16}" + "".join(f"{s:>30}" for s, *_ in COMPARISONS))
    for cat in results["category"].unique():
        cells = []
        for suffix, *_ in COMPARISONS:
            r = results[(results["category"] == cat) & (results["comparison"] == suffix)].iloc[0]
            star = "*" if r["significant"] else " "
            cells.append(f"{r['diff']:+.3f}{star} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")
        print(f"{cat:<16}" + "".join(f"{c:>30}" for c in cells))
    cats = results[results["category"] != OVERALL]
    for suffix, *_ in COMPARISONS:
        sub = cats[cats["comparison"] == suffix]
        print(f"  {suffix}: {int(sub['significant'].sum())}/{len(sub)} significant; "
              f"average gain across categories {sub['diff'].mean():+.4f}")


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
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw from the saved CSVs without rerunning the bootstrap (fast; for layout changes)")
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.plot_only:
        for agg in ("mean", "ensemble"):
            results[agg] = pd.read_csv(out_dir / f"{agg}_ablation_results.csv")
    else:
        split = load_split(args.split)
        test = split[split["belief_type"] == "test"].reset_index(drop=True)
        for agg in ("mean", "ensemble"):
            preds = load_predictions(args.results_dir, config["models"], agg, test)
            results[agg] = analyze(test, preds, args.n_boot, args.seed)
            results[agg].to_csv(out_dir / f"{agg}_ablation_results.csv", index=False)
            summarize(results[agg], agg)
    path = out_dir / "fig4_condition_gains.pdf"
    plot_figure(results, path)
    print(f"Saved {path}")

if __name__ == "__main__":
    main()
