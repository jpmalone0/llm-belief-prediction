from pathlib import Path
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import sys

# --- repo import path ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from libs import data_loader, evaluation_metrics, config_loader

# --- Load config ---
config_path = PROJECT_ROOT / "workflow" / "config.yaml"
config = config_loader.load_config(config_file=config_path)

RESULTS_ROOT = Path(config['results_directory'])
FIG_DIR = RESULTS_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

models = config.get('models', [])

# We only analyze experiment types that actually include context beliefs
EXPTS = ("context_beliefs", "beliefs_demographics")

# --- Binning setup ---
bins = [0, 2, 10, 20, 30, 40, 50, float('inf')]
labels = ["0-2", "3-10", "11-20", "21-30", "31-40", "41-50", "50+"]

# --- Load all models (context-bearing settings only) and compute num_context_beliefs ---
all_rows = []
for model_name in models:
    for expt in EXPTS:
        model_file = RESULTS_ROOT / model_name / f"{model_name}_{expt}.csv"
        if not model_file.is_file():
            continue

        df = data_loader.load_model_csv(model_file)

        # Robust count from stringified list column (fallback to "[]")
        s = df.get("context_beliefs", pd.Series(["[]"] * len(df))).astype(str).fillna("[]")
        df["num_context_beliefs"] = s.str.count(",") + (s.str.strip() != "[]").astype(int)

        df["model"] = model_name
        df["expt"] = expt
        all_rows.append(df)

if not all_rows:
    raise SystemExit("No rows loaded for 'context_beliefs' or 'beliefs_demographics'. Check results directory/files.")

full_df = pd.concat(all_rows, ignore_index=True)

# Bin context beliefs
full_df["bin"] = pd.cut(
    full_df["num_context_beliefs"],
    bins=bins,
    labels=labels,
    right=True,
    include_lowest=True
)

# --- Compute F1 per model and per bin ---
grouped = full_df.groupby(["model", "bin"], observed=True)
metrics = []
for (model_name, bin_label), group in grouped:
    if group.empty or pd.isna(bin_label):
        continue
    tp, fp, fn, tn, fp_i, fn_i = evaluation_metrics.tally_responses(group)
    f1 = evaluation_metrics.adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i)
    metrics.append({
        "model": model_name,
        "bin": bin_label,
        "num_examples": len(group),
        "macro_f1": f1
    })

metrics_df = pd.DataFrame(metrics)

# --- Average across models (respect bin order) ---
avg_df = (
    metrics_df.groupby("bin", observed=True)["macro_f1"]
    .mean()
    .reindex(labels)
    .reset_index()
)
avg_df["model"] = "All models"

# --- Print results ---
for model_name in models:
    binned = (
        metrics_df[metrics_df["model"] == model_name]
        .set_index("bin").reindex(labels).reset_index()
    )
    print(f"\n{model_name}:")
    for _, row in binned.dropna(subset=["macro_f1"]).iterrows():
        print(f"  Bin {row['bin']}: {row['macro_f1']:.4f} ({int(row['num_examples'])} examples)")

print("\n=== Average F1 across all models ===")
for _, row in avg_df.dropna(subset=["macro_f1"]).iterrows():
    print(f"  Bin {row['bin']}: {row['macro_f1']:.4f}")

# --- Plot (colorblind-friendly, markers only) ---
plt.figure(figsize=(6.4, 4))
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "font.family": "cmr10",
    "legend.fontsize": 9
})

cmap = plt.get_cmap("tab10")
colors = [cmap(i % 10) for i in range(len(models))]
markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'X']

# Plot individual models
for i, model_name in enumerate(models):
    binned = (
        metrics_df[metrics_df["model"] == model_name]
        .set_index("bin").reindex(labels).reset_index()
    )
    plt.plot(
        binned["bin"],
        binned["macro_f1"],
        marker=markers[i % len(markers)],
        linestyle='-',
        color=colors[i % len(colors)],
        markersize=6,
        label=model_name,
        linewidth=1.5
    )

# Plot average across models
plt.plot(
    avg_df["bin"],
    avg_df["macro_f1"],
    marker="o",
    linestyle="-",
    color="black",
    linewidth=2.5,
    markersize=8,
    label="All models (avg)"
)

plt.xlabel("Number of Context Beliefs (binned)")
plt.ylabel("Macro F1 Score")
plt.title("Macro F1 vs Number of Context Beliefs by Model")
plt.ylim(0.45, 0.7)
plt.xticks(rotation=45)
plt.grid(True, linestyle="--", alpha=0.3)
handles, labels = plt.gca().get_legend_handles_labels()

plt.legend(
    handles, labels,
    title="Model",
    fontsize=7,
    title_fontsize=8,
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),  # put legend entirely outside
    borderaxespad=0.,
    frameon=True,
    markerscale=0.7,
    handlelength=1.2,
    handletextpad=0.4
)

# Make room on the right for the legend
plt.subplots_adjust(left=0.15, right=0.85)
plt.savefig(FIG_DIR / "f1_vs_num_context_beliefs_models.pdf", bbox_inches='tight')
plt.show()
