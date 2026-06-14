import yaml
import pandas as pd

with open('../workflow/config.yaml') as f:
    config = yaml.safe_load(f)

# Load data paths
processed_ddo_df_path = config['processed_ddo_df']
ablation_csv = config['ablation_split']

# Load datasets
processed_ddo_df = pd.read_pickle(processed_ddo_df_path)
ablation_split = pd.read_csv(ablation_csv)

def get_stats(df, group_name, list_col=None):
    """Calculates unique users, total items, mean, and std dev."""
    if list_col:
        # Handling columns containing lists
        counts = df[list_col].apply(len)
        unique_users = len(df)
        total_items = counts.sum()
    else:
        # Handling row-based data
        counts = df.groupby('username').size()
        unique_users = df['username'].nunique()
        total_items = len(df)
        
    return {
        'Group': group_name,
        'Unique Users': unique_users,
        'Total Items': total_items,
        'Mean': counts.mean(),
        'Std Dev': counts.std()
    }

results = []

# 1. Raw Beliefs (processed_ddo_df)
# Total Items = len(df), Unique Users = len(set(df['username']))
results.append(get_stats(processed_ddo_df, "Beliefs (Raw)"))

# 2. Total Beliefs from Ablation Split
results.append(get_stats(ablation_split, "Beliefs (Ablation)"))

# 3. Individual Split Stats
for b_type in sorted(ablation_split['belief_type'].unique()):
    subset = ablation_split[ablation_split['belief_type'] == b_type]
    results.append(get_stats(subset, f"  - {b_type}"))

# Create summary DataFrame
summary_df = pd.DataFrame(results)

print("\nSummary Statistics: DDO Overview")
print("-" * 85)
print(f"{'Data Group':<20} {'Unique Users':<15} {'Total Items':<15} {'Mean':<10} {'Std Dev':<10}")
print("-" * 85)
for _, row in summary_df.iterrows():
    print(f"{row['Group']:<20} {int(row['Unique Users']):<15} {int(row['Total Items']):<15} {row['Mean']:<10.2f} {row['Std Dev']:<10.2f}")
print("-" * 85)