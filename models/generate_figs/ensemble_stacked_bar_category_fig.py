import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.ticker import MultipleLocator


def add_bracket(ax, x0, x1, y, text, height=0.02, fontsize=8):
    """Add a square bracket with a label above a group of bars."""
    ax.add_line(mlines.Line2D([x0, x0], [y, y + height], color="black", linewidth=1))
    ax.add_line(mlines.Line2D([x0, x1], [y + height, y + height], color="black", linewidth=1))
    ax.add_line(mlines.Line2D([x1, x1], [y, y + height], color="black", linewidth=1))
    ax.text((x0 + x1) / 2, y + height + 0.01, text,
            ha="center", va="bottom", fontsize=fontsize, fontweight="bold")

def main():
    # Config
    results_root = Path("/data3/jpmalone/LLM_belief_prediction_results")
    experiment_types = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]

    # Load CSVs (ensemble)
    dfs = []
    ensemble_dir = results_root / "category_results"
    for expt in experiment_types:
        csv_path = ensemble_dir / f"ensemble_{expt}_categorical_results.csv"
        if not csv_path.is_file():
            print(f"No CSV found: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        df['experiment_type'] = expt
        df['category'] = df['category'].astype(str).str.strip()
        dfs.append(df)

    if not dfs:
        print("No data found for stacked bar plot.")
        sys.exit(1)

    all_data = pd.concat(dfs, ignore_index=True)
    all_data = all_data[all_data['category'] != '__unknown__']

    # Average F1 per (category, experiment_type)
    # Unfilled for ranking (avoid NaN->0 distortion); filled for plotting
    avg_f1_unfilled = (
        all_data
        .groupby(['category', 'experiment_type'])['macro_f1']
        .mean()
        .unstack()
        .reindex(columns=experiment_types)
    )
    avg_f1 = avg_f1_unfilled.fillna(0)

    # ---- SAME ORDERING/GROUPING AS YOUR OTHER FILE ----
    # Group by which experiment is highest; ties resolved by this order
    GROUP_ORDER = ['beliefs_demographics', 'context_beliefs', 'demographics', 'blind']

    # Rank score = max across experiments (matches top of each stacked bar)
    rank_scores = avg_f1_unfilled.max(axis=1, skipna=True).fillna(-np.inf)

    # Top experiment per category with tie-break by GROUP_ORDER (column order)
    top_expt = avg_f1_unfilled[GROUP_ORDER].apply(lambda row: row[GROUP_ORDER].idxmax(), axis=1)

    # Build grouped lists of categories, sorted by rank desc inside each group
    groups = {expt: [] for expt in GROUP_ORDER}
    for cat, expt in top_expt.items():
        if cat in avg_f1.index:
            groups[expt].append(cat)
    for expt in GROUP_ORDER:
        groups[expt].sort(key=lambda c: rank_scores[c], reverse=True)

    # Flatten final order
    ordered_cats = [c for expt in GROUP_ORDER for c in groups[expt]]
    if not ordered_cats:
        print("No categories after grouping.")
        sys.exit(1)
    avg_f1 = avg_f1.loc[ordered_cats]

    # Colors
    colors = {
        "blind": "black",
        "demographics": "slategrey",
        "context_beliefs": "dimgray",
        "beliefs_demographics": "lightgrey"
    }

    # Compute x-positions with gaps between groups
    plt.rcParams.update({"font.family": "cmr10"})
    gap = 0.6
    x_positions = []
    group_boundaries = []  # (start, end, expt)
    cur = 0.0
    for expt in GROUP_ORDER:
        cats = groups[expt]
        if not cats:
            continue
        start = cur
        for _ in cats:
            x_positions.append(cur)
            cur += 1.0
        end = cur - 1.0
        group_boundaries.append((start, end, expt))
        cur += gap
    x_positions = np.array(x_positions, dtype=float)


    # Nice legend labels
    legend_label_map = {
        "blind": "Blind",
        "demographics": "Demographics",
        "context_beliefs": "Context beliefs",
        "beliefs_demographics": "Beliefs + Demographics",
    }

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(6.4, 4))
    bar_width = 0.8
    seen_labels = set()

    for i, cat in enumerate(avg_f1.index):
        row = avg_f1.loc[cat]
        order = row.sort_values(ascending=True).index.tolist()  # bottom -> top
        prev = 0.0
        for expt in order:
            val = float(row[expt])
            height = val - prev
            if height < 0 and abs(height) < 1e-9:
                height = 0.0
            label = None
            if expt not in seen_labels:
                label = legend_label_map.get(expt, expt)
                seen_labels.add(expt)
            ax.bar(
                x_positions[i],
                height,
                bar_width,
                bottom=prev,
                edgecolor='none',
                color=colors[expt],
                label=label
            )
            seen_labels.add(expt)
            prev = val

    ax.set_xticks(x_positions)
    ax.set_xticklabels(avg_f1.index, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel("Macro F1 Score", fontsize=9)
    ax.set_xlabel("Category", fontsize=9)
    ax.set_title("Macro F1 Score by Category (Ensemble)", fontsize=12)
    ax.tick_params(axis='y', labelsize=8)

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=8, loc='lower left', framealpha=1)

    # Brackets with the same group labels
    ymax = 0.85
    label_map = {
        'beliefs_demographics': "Group 1",
        'context_beliefs': "Group 2",
        'demographics': 'Group 3',
        'blind': 'Group 4',
    }
    for x0, x1, expt in group_boundaries:
        add_bracket(ax, x0 - 0.05, x1 + 0.05, y=ymax*0.9, text=label_map.get(expt, expt))
    ax.set_ylim(0.15, ymax)

    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.tick_params(axis='y', which='major', length=8, width=1)
    ax.tick_params(axis='y', which='minor', length=4, color='gray')

    # Save figure
    fig_dir = results_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "ensemble_categorical_stacked_chart.pdf"
    plt.tight_layout()
    plt.savefig(out_path, format='pdf')
    plt.show()
    print(f"Saved figure to: {out_path}")

if __name__ == "__main__":
    main()
