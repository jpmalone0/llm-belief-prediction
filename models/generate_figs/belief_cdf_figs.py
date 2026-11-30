"""Figure 1: cumulative distribution of beliefs per user (context and test).

One panel with two lines, context beliefs and test beliefs, on a logarithmic
x-axis so the full range of counts (1 to several hundred) is shown without a
capped final bin. Drawn at its printed size in the shared figure style.

Reads the final split (data/derived/ablation_split.pkl by default), the one
the experiments used: 5,712 users after dropping users with two or fewer
context beliefs. The cluster's ablation_split.csv predates that step and
has 63 extra users, so it should not be used here. Also prints the per-subset
counts reported in Table 2.

Usage:
    python models/generate_figs/belief_cdf_figs.py [--split FILE] [--out-dir DIR]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from libs.baseline import load_split
from libs.config_loader import load_config
from libs.figstyle import RC_PARAMS, SAVE_KW

SUBSETS = [  # (belief_type, legend label, line style)
    ("context", "Context beliefs", {"color": "black", "linestyle": "-"}),
    ("test", "Test beliefs", {"color": "0.45", "linestyle": "--"}),
]
X_TICKS = [2 ** k for k in range(11)]   # 1, 2, 4, ..., 1024; matches the doubling bins of Figure S1
FIGSIZE = (3.4, 2.3)   # printed size, inches


def ecdf(counts: pd.Series) -> tuple:
    """Step CDF: x = each distinct count, y = fraction of users with at most x."""
    values = np.sort(counts.to_numpy())
    x = np.unique(values)
    y = np.searchsorted(values, x, side="right") / len(values)
    return x, y


def plot(df: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update(RC_PARAMS)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    max_count = 1
    for belief_type, label, style in SUBSETS:
        counts = df[df["belief_type"] == belief_type].groupby("username").size()
        x, y = ecdf(counts)
        ax.step(x, y, where="post", linewidth=1.0, label=label, **style)
        max_count = max(max_count, x.max())

    ax.set_xscale("log")
    ax.set_xlim(0.9, max_count * 1.1)
    ax.xaxis.set_major_locator(FixedLocator([t for t in X_TICKS if t <= max_count * 1.1]))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())   # no base-10 minor ticks between powers of 2
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of beliefs per user (log scale)")
    ax.set_ylabel("Cumulative fraction of users")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, **SAVE_KW)
    plt.close(fig)


def print_user_stats(df_subset: pd.DataFrame, name: str) -> None:
    per_user = df_subset.groupby("username").size()
    print(f"{name}: users={per_user.size}, beliefs={len(df_subset)}, "
          f"mean beliefs/user={per_user.mean():.2f}, std={per_user.std(ddof=1):.2f}, "
          f"max={per_user.max()}")


def main():
    config = load_config(REPO_ROOT / "workflow" / "config.yaml")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", type=Path,
                        default=REPO_ROOT / "data" / "derived" / "ablation_split.pkl")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(config["results_directory"]) / "figures")
    args = parser.parse_args()

    df = load_split(args.split)
    path = args.out_dir / "fig1_beliefs_per_user_cdf.pdf"
    plot(df, path)
    print(f"Saved {path}")
    print_user_stats(df, "All beliefs")
    for belief_type, label, _ in SUBSETS:
        print_user_stats(df[df["belief_type"] == belief_type], label)


if __name__ == "__main__":
    main()
