import sys
from pathlib import Path
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.ticker import MultipleLocator

def add_bracket(ax, x0, x1, y, text, height=0.02, fontsize=8):
  
    ax.add_line(mlines.Line2D([x0, x0], [y, y + height], color="black", linewidth=1.5))
    ax.add_line(mlines.Line2D([x0, x1], [y + height, y + height], color="black", linewidth=1.5))
    ax.add_line(mlines.Line2D([x1, x1], [y, y + height], color="black", linewidth=1.5))

    # Add text centered above the bracket
    ax.text((x0 + x1) / 2, y + height + 0.02, text,
            ha="center", va="bottom", fontsize=fontsize, fontweight="bold")

def main():
    script_dir = Path(__file__).parent
    config_path = script_dir.parent.parent / "workflow" / "config.yaml"
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    experiment_type = sys.argv[1] if len(sys.argv) > 1 else config['experiment_type']
    results_dir = Path(config['results_directory'])

    combined = []
    for model in config.get('models', []):
        cat_csv = results_dir / model / f"{model}_{experiment_type}_categorical_results.csv"
        if not cat_csv.is_file():
            continue
        dfm = pd.read_csv(cat_csv)
        for _, rowm in dfm.iterrows():
            combined.append({
                'model':    model,
                'category': str(rowm['category']).strip(),
                'macro_f1': rowm['macro_f1'],
                'count':    rowm['count'],
            })

    if not combined:
        print(f"No data found to analyze in {results_dir}.")
        return

    combined_df = pd.DataFrame(combined).sort_values(by='macro_f1', ascending=False)
    pivot = combined_df.pivot(index='model', columns='category', values='macro_f1')

    # Descriptives
    stds = pivot.std(axis=0, skipna=True)
    means = pivot.mean(axis=0, skipna=True)

    # Full Category Average F1 Table
    counts_by_cat = {}
    for model in config.get('models', []):
        cat_csv = results_dir / model / f"{model}_{experiment_type}_categorical_results.csv"
        if not cat_csv.is_file():
            continue
        dfm = pd.read_csv(cat_csv)
        for _, rowm in dfm.iterrows():
            cat = str(rowm['category']).strip()
            if cat not in counts_by_cat:
                counts_by_cat[cat] = rowm['count']

    print("\n=== Average F1 Score, Std Dev, and Total Beliefs by Category ===")
    print(f"{'Category':<20} {'Avg F1':>10} {'Std Dev':>10} {'Total Beliefs':>15}")
    for category in means.sort_values(ascending=False).index:
        avg_f1 = means[category]
        std_f1 = stds.get(category, float('nan'))
        count = counts_by_cat.get(category, 'N/A')
        print(f"{category:<20} {avg_f1:10.4f} {std_f1:10.4f} {count:15}")

    experiment_types = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]

    # Load F1 results for all settings
    dfs = []
    for model in config.get('models', []):
        model_dir = Path(config['results_directory']) / model
        for expt in experiment_types:
            csv_path = model_dir / f"{model}_{expt}_categorical_results.csv"
            if not csv_path.is_file():
                continue
            df = pd.read_csv(csv_path)
            df['experiment_type'] = expt
            df['model'] = model
            df['category'] = df['category'].astype(str).str.strip()
            dfs.append(df)

    if not dfs:
        print("No data found for stacked bar plot.")
        sys.exit(1)

    all_data = pd.concat(dfs, ignore_index=True)

    # ---------- Build tables ----------
    # Unfilled (for ranking) so NaNs don't become zeros
    avg_f1_unfilled = (
        all_data
        .groupby(['category', 'experiment_type'])['macro_f1']
        .mean()
        .unstack()
        .reindex(columns=experiment_types)
    )
    # Filled (for plotting)
    avg_f1 = avg_f1_unfilled.fillna(0)

    # ---------- Grouped, descending order ----------
    # Group by which experiment has the highest F1 for that category.
    # Ties broken by this priority (also defines group order on the plot):
    GROUP_ORDER = ['beliefs_demographics', 'context_beliefs','demographics','blind']

    # Rank score = max across experiments (matches top of each bar)
    rank_scores = avg_f1_unfilled.max(axis=1, skipna=True).fillna(-np.inf)

    # Compute top experiment per category with tie-break by GROUP_ORDER
    top_expt = avg_f1_unfilled[GROUP_ORDER].apply(
        lambda row: row[GROUP_ORDER].idxmax(), axis=1
    )

    # Build groups: expt -> list of categories sorted by rank (desc)
    groups = {expt: [] for expt in GROUP_ORDER}
    for cat, expt in top_expt.items():
        if cat in avg_f1.index:
            groups[expt].append(cat)
    for expt in GROUP_ORDER:
        groups[expt].sort(key=lambda c: rank_scores[c], reverse=True)

    # Flatten to final order
    ordered_cats = [c for expt in GROUP_ORDER for c in groups[expt]]
    avg_f1 = avg_f1.loc[ordered_cats]

    # Map experiment types to colors
    colors = {
        "blind": "black",
        "demographics": "slategrey",
        "context_beliefs": "dimgray",
        "beliefs_demographics": "lightgrey"
    }

    # Positions with gaps between groups
    plt.rcParams.update({"font.family": "cmr10"})
    gap = 0.6
    x_positions = []
    group_bounds = []   # (x0, x1, expt)
    current = 0.0
    for expt in GROUP_ORDER:
        cats = groups[expt]
        if not cats:
            continue
        start = current
        for _ in cats:
            x_positions.append(current)
            current += 1.0
        end = current - 1.0
        group_bounds.append((start, end, expt))
        current += gap
    x_positions = np.array(x_positions)

    # Nice legend labels
    legend_label_map = {
        "blind": "Blind",
        "demographics": "Demographics",
        "context_beliefs": "Context beliefs",
        "beliefs_demographics": "Beliefs + Demographics",
    }

    # --- Plot stacked bars ---
    fig, ax = plt.subplots(figsize=(6.4,4))
    bar_width = 0.8
    seen_labels = set()

    for i, cat in enumerate(avg_f1.index):
        row = avg_f1.loc[cat]
        # Stack bottom->top by ascending value
        order = row.sort_values(ascending=True).index.tolist()
        prev_val = 0.0
        for expt in order:
            val = float(row[expt])
            height = val - prev_val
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
                bottom=prev_val,
                edgecolor='none',
                color=colors[expt],
                label=label
            )
            seen_labels.add(expt)
            prev_val = val

    # X ticks
    ax.set_xticks(x_positions)
    ax.set_xticklabels(avg_f1.index, rotation=45, ha='right', fontsize=9)


    # Legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=8, loc='lower left', framealpha=1)

    ax.set_ylabel("Macro F1 Score", fontsize=9)
    ax.set_xlabel("Category", fontsize=9)
    ax.set_title("Macro F1 Score by Category", fontsize=12)
    ax.tick_params(axis='y', labelsize=8)

    # Brackets per group with labels
    ymax = 0.85
    label_map = {
        'beliefs_demographics': "Group 1",
        'context_beliefs': "Group 2",
        'demographics': 'Group 3',
        'blind': 'Group 4',
    }
    for x0, x1, expt in group_bounds:
        add_bracket(ax, x0 - 0.05, x1 + 0.05, y=ymax*0.9, text=label_map.get(expt, expt))
    ax.set_ylim(0.15, ymax)

    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.tick_params(axis='y', which='major', length=8, width=1)
    ax.tick_params(axis='y', which='minor', length=4, color='gray')

    fig_dir = Path(config['results_directory']) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / "categorical_stacked_chart.pdf"
    plt.tight_layout()
    plt.savefig(out_path, format='pdf')
    plt.show()
    print(f"\nSaved figure to: {out_path}")

if __name__ == "__main__":
    main()
