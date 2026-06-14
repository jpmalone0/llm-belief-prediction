from pathlib import Path
import yaml
import pandas as pd
import ast
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from libs import data_loader, evaluation_metrics, config_loader

# --- Load config ---
script_dir = Path(__file__).parent
config_path = script_dir.parent.parent / "workflow/config.yaml"
config = config_loader.load_config(config_file=config_path)

results_dir = Path(config['results_directory']) / "figures"
models = config.get('models', [])

# --- Binning setup ---
bins = [0, 2, 10, 20, 30, 40, 50, float('inf')]
labels = ["0-2","3-10","11-20","21-30","31-40","41-50","50+"]

# --- Load all models and combine ---
all_rows = []
for model_name in models:
    model_file = results_dir.parent / config['experiment_type'] / f"{model_name}_{config['experiment_type']}.csv"
    df = data_loader.load_model_csv(model_file)
    # Faster parsing using eval once per row
    s = df["context_beliefs"].fillna("[]").astype(str)
    df["num_context_beliefs"] = s.str.count(",") + (s.str.strip() != "[]").astype(int)
    all_rows.append(df)

# Concatenate all models
full_df = pd.concat(all_rows, ignore_index=True)

# Bin context beliefs
full_df["bin"] = pd.cut(full_df["num_context_beliefs"], bins=bins, labels=labels, right=True, include_lowest=True)

# --- Compute F1 per category and bin efficiently ---
grouped = full_df.groupby(["category","bin"])
all_metrics = []

for (category, bin_label), group in grouped:
    if group.empty or pd.isna(bin_label):
        continue
    tp, fp, fn, tn, fp_i, fn_i = evaluation_metrics.tally_responses(group)
    f1 = evaluation_metrics.adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i)
    all_metrics.append({
        "category": category,
        "bin": bin_label,
        "num_examples": len(group),
        "macro_f1": f1
    })

metrics_df = pd.DataFrame(all_metrics)

# --- Compute overall average per bin across all categories ---
avg_df = metrics_df.groupby("bin")["macro_f1"].mean().reset_index()
avg_df["category"] = "Average"

# Append average to metrics_df for plotting
metrics_df_with_total = pd.concat([metrics_df, avg_df], ignore_index=True)

# --- Plot ---
plt.figure(figsize=(12,6))

# Generate distinct colors for all categories
categories = [c for c in metrics_df["category"].unique() if c != "Average"]
num_categories = len(categories)
color_map = cm.get_cmap('tab20', num_categories)
colors = [color_map(i/num_categories) for i in range(num_categories)]
color_dict = dict(zip(categories, colors))

for category, cat_df in metrics_df.groupby("category"):
    if category == "Average":
        continue
    cat_df = cat_df.sort_values("bin")
    plt.plot(cat_df["bin"], cat_df["macro_f1"], marker="o", alpha=0.7, label=category, color=color_dict[category])

# Plot overall average
avg_df_sorted = metrics_df_with_total[metrics_df_with_total["category"] == "Average"].sort_values("bin")
plt.plot(avg_df_sorted["bin"], avg_df_sorted["macro_f1"], marker="o", linestyle="-", color="black", linewidth=2, label="Average")

plt.xlabel("Number of Context Beliefs (binned)")
plt.ylabel("Macro F1 Score")
plt.title("Macro F1 vs Number of Context Beliefs by Category")
plt.ylim(0.2,.8)
plt.xticks(rotation=45)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=8, ncol=2, title="Category")
plt.tight_layout()
plt.savefig(results_dir / "f1_vs_num_context_beliefs_category.jpg", dpi=300)
plt.show()
