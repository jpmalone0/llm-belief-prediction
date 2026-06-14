import sys
from pathlib import Path
import yaml
import pandas as pd
import matplotlib.pyplot as plt

def main():
    script_dir = Path(__file__).parent
    config_path = script_dir.parent / "workflow" / "config.yaml"
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    experiment_type = sys.argv[1] if len(sys.argv) > 1 else config['experiment_type']
    results_dir = Path(config['results_directory']) / experiment_type

    combined = []
    
    for model in config.get('models', []):
        cat_csv = results_dir / model / f"{model}_{experiment_type}_categorical_results.csv"
        if not cat_csv.is_file():
            continue
        dfm = pd.read_csv(cat_csv)
        for _, rowm in dfm.iterrows():
            combined.append({
                'model':    model,
                'category': rowm['category'],
                'macro_f1': rowm['macro_f1'],
                'count':    rowm['count'],
            })

    if not combined:
        print(f"No data found to analyze in {results_dir}.")
        return

    combined_df = pd.DataFrame(combined)
    combined_df = combined_df.sort_values(by='macro_f1', ascending=False)

    pivot = combined_df.pivot(index='model', columns='category', values='macro_f1')

    ### Highest std category
    stds = pivot.std(axis=0, skipna=True)

    means = pivot.mean(axis=0, skipna=True)

    
    ### Full Category Average F1 Table
    counts_by_cat = {}
    for model in config.get('models', []):
        cat_csv = results_dir / model / f"{model}_{experiment_type}_categorical_results.csv"
        if not cat_csv.is_file():
            continue
        dfm = pd.read_csv(cat_csv)
        for _, rowm in dfm.iterrows():
            if rowm['category'] not in counts_by_cat:
                counts_by_cat[rowm['category']] = rowm['count']

    print("\n=== Average F1 Score, Std Dev, and Total Beliefs by Category ===")
    print(f"{'Category':<20} {'Avg F1':>10} {'Std Dev':>10} {'Total Beliefs':>15}")

    for category in means.sort_values(ascending=False).index:
        avg_f1 = means[category]
        std_f1 = stds.get(category, float('nan'))
        count = counts_by_cat.get(category, 'N/A')
        print(f"{category:<20} {avg_f1:10.4f} {std_f1:10.4f} {count:15}")


    # Hardcoded list of experiment types in order (from base to most informative)
    experiment_types = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]

    # Load F1 results for each setting
    dfs = []
    for expt in experiment_types:
        expt_results_dir = Path(config['results_directory']) / expt
        for model in config.get('models', []):
            csv_path = expt_results_dir / model / f"{model}_{expt}_categorical_results.csv"
            if not csv_path.is_file():
                continue
            df = pd.read_csv(csv_path)
            df['experiment_type'] = expt
            df['model'] = model
            dfs.append(df)

    if not dfs:
        print("No data found for stacked bar plot.")
        sys.exit(1)

    all_data = pd.concat(dfs, ignore_index=True)

    # Calculate average F1 per (category, experiment_type)
    avg_f1 = (
        all_data
        .groupby(['category', 'experiment_type'])['macro_f1']
        .mean()
        .unstack()  # index: category, columns: experiment_type
        .fillna(0)
    )

    # Sort categories by beliefs demographics
    avg_f1_total = avg_f1["beliefs_demographics"]
    sorted_categories = avg_f1_total.sort_values(ascending=False).index

    avg_f1_plot = avg_f1.loc[sorted_categories, experiment_types]

    # Plot settings
    plt.rcParams.update({
        "font.family": "cmr10"
    })

    colors = {
        "blind": "black",
        "demographics": "slategrey",
        "context_beliefs": "grey",
        "beliefs_demographics": "lightgrey"
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    avg_f1_plot.plot(
        kind='bar',
        ax=ax,
        color=[colors.get(k, "black") for k in experiment_types],
        width=0.8
    )

    ax.set_ylabel("Macro F1 Score", fontsize=14)
    ax.set_xlabel("Category", fontsize=14)
    ax.set_title("Macro F1 Score by Category and Experimental Condition", fontsize=16)
    ax.set_xticklabels(sorted_categories, rotation=45, ha='right', fontsize=11)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_ylim(0.35, 0.65)
    ax.legend(title='Experiment Type', fontsize=10, title_fontsize=11)

    results_dir = Path(config['results_directory']) / "figures"
    plt.tight_layout()
    plt.savefig(f"{results_dir}/categorical_bar_chart.jpg", format='jpg', dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
