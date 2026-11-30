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

    --agg mean      mean of the individual models (top row of Figure 4)
    --agg ensemble  majority vote of the models (bottom row)
    --agg both      both (default)

Outputs <agg>_ablation_<comparison>.pdf (one per comparison, as before) and
<agg>_ablation_results.csv with every number plotted.

Usage:
    python models/generate_figs/ablation_significance_fig.py [--agg both]
        [--results-dir DIR] [--split FILE] [--out-dir DIR]
        [--n-boot 10000] [--seed 42]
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
from libs.results_loader import load_predictions

OVERALL = "__overall__"
AGG_NAMES = {"mean": "Mean", "ensemble": "Ensemble"}
# (file suffix, condition A, condition B, title, x limits): the gain of A over B.
COMPARISONS = [
    ("demo_vs_blind", "demographics", "blind",
     "Demographics over Blind", (-0.31, 0.31)),
    ("ctx_vs_demo", "context_beliefs", "demographics",
     "Context Beliefs over Demographics", (-0.31, 0.45)),
    ("syn_vs_ctx", "beliefs_demographics", "context_beliefs",
     "Beliefs + Demographics over Context Beliefs", (-0.25, 0.25)),
]
# Kept from the original Figure 4 scripts.
RC_PARAMS = {"font.family": "cmr10", "axes.unicode_minus": False, "font.size": 8}


def analyze(test: pd.DataFrame, preds: dict, n_boot: int, seed: int) -> pd.DataFrame:
    is_agree = (test["label"] == "agree").to_numpy()
    users = test["username"].to_numpy()
    categories = test["category"].astype(str).str.strip().to_numpy()

    # Largest categories first, as in the original figure; Overall only in the CSV.
    order = pd.Series(categories).value_counts().index.tolist()
    groups = [(OVERALL, np.ones(len(test), dtype=bool))] + [(c, categories == c) for c in order]

    rows = []
    for name, mask in groups:
        for suffix, cond_a, cond_b, _, _ in COMPARISONS:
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


def plot_comparison(df: pd.DataFrame, title: str, x_limits: tuple, out_path: Path) -> None:
    """One panel in the original Figure 4 style; df rows are categories in plot order."""
    lo, hi = df["ci_low"].min(), df["ci_high"].max()
    if lo < x_limits[0] or hi > x_limits[1]:
        raise ValueError(f"{out_path.name}: intervals span [{lo:.3f}, {hi:.3f}], "
                         f"outside x limits {x_limits}; widen them")

    plt.rcParams.update(RC_PARAMS)
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    for i, (_, r) in enumerate(df.iterrows()):
        color = "black" if r["significant"] else "gray"
        ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]],
                    fmt="o", color=color, capsize=0, elinewidth=0.5, markersize=2)

    ax.set_title(title, fontsize=8, pad=10, loc="center")
    ax.set_xlabel(r"$\Delta$ Macro F1")
    ax.axvline(0, color="black", linewidth=0.5, linestyle="-")
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["category"])
    ax.invert_yaxis()
    ax.set_xlim(x_limits)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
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
    parser.add_argument("--agg", choices=["mean", "ensemble", "both"], default="both")
    parser.add_argument("--results-dir", type=Path, default=Path(config["results_directory"]))
    parser.add_argument("--split", type=Path,
                        default=project_root / "data" / "derived" / "ablation_split.pkl")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="defaults to <results-dir>/figures")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(args.split)
    test = split[split["belief_type"] == "test"].reset_index(drop=True)
    aggs = ["mean", "ensemble"] if args.agg == "both" else [args.agg]

    for agg in aggs:
        preds = load_predictions(args.results_dir, config["models"], agg, test)
        results = analyze(test, preds, args.n_boot, args.seed)
        results.to_csv(out_dir / f"{agg}_ablation_results.csv", index=False)
        cats = results[results["category"] != OVERALL]
        for suffix, _, _, title, x_limits in COMPARISONS:
            df = cats[cats["comparison"] == suffix]
            path = out_dir / f"{agg}_ablation_{suffix}.pdf"
            plot_comparison(df, f"Relative Macro F1 Gain ({AGG_NAMES[agg]}):\n{title}",
                            x_limits, path)
            print(f"Saved {path}")
        summarize(results, agg)


if __name__ == "__main__":
    main()
