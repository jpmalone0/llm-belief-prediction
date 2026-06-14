from pathlib import Path
import pandas as pd
import yaml
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from libs import data_loader, evaluation_metrics

config_path = SCRIPT_DIR.parent.parent / "workflow/config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

results_root = Path(config['results_directory'])
experiment_type = config['experiment_type']
models = config.get('models', [])

model_metrics = []
category_metrics = []

for model in models:
    candidates = [
        results_root / model / f"{model}_{experiment_type}.csv",
        results_root / experiment_type / model / f"{model}_{experiment_type}.csv",
    ]
    model_file = next((p for p in candidates if p.is_file()), None)
    if model_file is None:
        print(f"[warn] Missing raw CSV for {model}: tried {candidates[0]} and {candidates[1]}")
        continue

    df = data_loader.load_model_csv(model_file)

    # --- Model-wide metrics (all rows) ---
    tp, fp, fn, tn, fp_i, fn_i = evaluation_metrics.tally_responses(df)
    model_metrics.append({
        "model": model,
        "num_examples": len(df),
        "macro_f1": evaluation_metrics.adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i)
    })

    # --- Category-specific metrics ---
    if "category" not in df.columns:
        print(f"[warn] no 'category' column in {model_file}; skipping per-category for {model}.")
        continue

    for category, cat_df in df.groupby("category"):
        tp, fp, fn, tn, fp_i, fn_i = evaluation_metrics.tally_responses(cat_df)
        category_metrics.append({
            "model": model,
            "category": category,
            "num_examples": len(cat_df),
            "macro_f1": evaluation_metrics.adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i)
        })

if not model_metrics:
    raise SystemExit("No usable raw CSVs found. Check results_directory, experiment_type, and file layout.")

# --- Print model-wise metrics ---
print("\n=== Macro F1 by Model (all categories) ===")
for m in sorted(model_metrics, key=lambda x: x["macro_f1"], reverse=True):
    print(f"{m['model']:<40} {m['macro_f1']:.4f}")

# # --- Print category-wise metrics ---
# if not category_metrics:
#     raise SystemExit("No category-level rows collected (no 'category' data in raw CSVs).")

# print("\n=== Macro F1 by Category (all models) ===")
# category_df = pd.DataFrame(category_metrics)

# # Compute stats
# category_stats = category_df.groupby("category")["macro_f1"].agg(["mean", "std"])

# # Add best/worst model per category
# best_worst = category_df.groupby("category").apply(
#     lambda g: pd.Series({
#         "best_model": g.loc[g["macro_f1"].idxmax(), "model"],
#         "best_score": g["macro_f1"].max(),
#         "worst_model": g.loc[g["macro_f1"].idxmin(), "model"],
#         "worst_score": g["macro_f1"].min(),
#     })
# )

# # Merge stats and sort
# summary = category_stats.join(best_worst).sort_values("mean", ascending=False)

# # Pretty print table
# model_col_width = 20
# score_col_width = 6
# header = (
#     f"{'Category':<20}"
#     f"{'Mean F1':>10}"
#     f"{'Std F1':>10}   "
#     f"{'Best (model, F1)':<{model_col_width + score_col_width}}"
#     f"{'Worst (model, F1)':<{model_col_width + score_col_width}}"
# )
# print(header)
# print("-" * len(header))

# for cat, row in summary.iterrows():
#     best_name = f"{row['best_model']:<{model_col_width}}"
#     best_score = f"{row['best_score']:.4f}"
#     worst_name = f"{row['worst_model']:<{model_col_width}}"
#     worst_score = f"{row['worst_score']:.4f}"
#     print(f"{cat:<20}{row['mean']:.4f}{row['std']:>10.4f}   {best_name} {best_score:<{score_col_width}} {worst_name} {worst_score:<{score_col_width}}")
