"""Figure 1: cumulative distribution of beliefs per user (context and test).

Reads the final split (data/derived/ablation_split.pkl by default), the one
the experiments used: 5,712 users after dropping users with two or fewer
context beliefs. The cluster's ablation_split.csv predates that step and
has 63 extra users, so it should not be used here.

Usage:
    python models/generate_figs/belief_cdf_figs.py [--split FILE] [--out-dir DIR]
"""
import argparse
import sys
import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT  = SCRIPT_DIR.parent.parent
CONFIG_PATH = REPO_ROOT / "workflow" / "config.yaml"
sys.path.insert(0, str(REPO_ROOT))

from libs.baseline import load_split

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--split", type=Path, default=REPO_ROOT / "data" / "derived" / "ablation_split.pkl")
parser.add_argument("--out-dir", type=Path, default=Path(config["results_directory"]) / "figures")
args = parser.parse_args()

# Updated RC params for the "clean, despined" look
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],    
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "grid.color": "black",
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.3,
    "axes.formatter.use_mathtext": True
})

if not args.split.exists():
    raise FileNotFoundError(f"Split file not found: {args.split}")

df = load_split(args.split)

def plot_cdf(df_subset: pd.DataFrame, title_suffix: str, filename_suffix: str):
    user_counts = df_subset.groupby('username').size()

    higher_beliefs_size = 48
    bins = list(range(0, higher_beliefs_size + 1)) + [float('inf')]
    counts, _ = np.histogram(user_counts, bins=bins)

    total = counts.sum()
    cdf = np.cumsum(counts) / total if total else np.zeros_like(counts, dtype=float)

    x_positions = np.arange(len(cdf))
    
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    
    ax.plot(
        x_positions, 
        cdf, 
        linestyle='-', 
        color='black',
        linewidth=1.2,
        label='CDF',
        alpha=0.9
    )

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Grid settings
    ax.grid(True, which='major', axis='y')
    ax.grid(False, axis='x')

    ax.set_xlabel('Number of Beliefs')
    ax.set_ylabel('Cumulative Fraction')
    ax.set_title(f'CDF of {title_suffix}', pad=10)
    
    step = 4
    ticks = list(range(0, len(x_positions)-1, step)) 
    ticks.append(len(x_positions)-1) # Force inclusion of the last index
    
    labels = []
    for t in ticks:
        if t == len(x_positions) - 1:
            labels.append(f"{higher_beliefs_size}+")
        else:
            labels.append(str(t))  # histogram index t holds users with exactly t beliefs

    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=0)
    
    # Ensure the view covers the full range
    ax.set_xlim(-0.5, len(x_positions) + 0.5)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()

    fig_dir = args.out_dir
    fig_dir.mkdir(parents=True, exist_ok=True)
    outfile = fig_dir / f'belief_count_cdf_{filename_suffix}.pdf'

    print(f"saved to {outfile}")
    plt.savefig(outfile, format='pdf', dpi=1200, bbox_inches='tight', metadata={"CreationDate": None})
    plt.close()

# Execute plots
plot_cdf(df, "All Beliefs", "all")
plot_cdf(df[df["belief_type"] == "context"], "Context Beliefs", "context")
plot_cdf(df[df["belief_type"] == "test"], "Test Beliefs", "test")

def print_user_stats(df_subset: pd.DataFrame, subset_name: str):
    n_users = df_subset['username'].nunique()
    user_counts = df_subset.groupby('username').size()
    mean_beliefs = user_counts.mean() if n_users else 0
    std_beliefs  = user_counts.std(ddof=1) if n_users > 1 else 0
    print(f"{subset_name}: users={n_users}, beliefs={len(df_subset)}, "
          f"mean beliefs/user={mean_beliefs:.2f}, std={std_beliefs:.2f}")

print_user_stats(df, "All Beliefs")
print_user_stats(df[df["belief_type"] == "context"], "Context Beliefs")
print_user_stats(df[df["belief_type"] == "test"], "Test Beliefs")