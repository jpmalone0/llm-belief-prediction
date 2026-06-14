# models/generate_figs/build_mean_category_csvs.py
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
import sys

# --- repo-aware paths (no libs import needed) ---
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT  = SCRIPT_DIR.parents[1]              # <repo>/
CONFIG_PATH = REPO_ROOT / "workflow" / "config.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

results_root = Path(config["results_directory"])
models = config.get("models", [])
experiment_types = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]

out_dir = results_root / "category_results"
out_dir.mkdir(parents=True, exist_ok=True)

def pick_count(s: pd.Series) -> int:
    """Prefer a consistent count; warn on disagreements and take the max."""
    vals = pd.to_numeric(s, errors="coerce").dropna().unique()
    if len(vals) == 0:
        return 0
    if len(vals) == 1:
        return int(vals[0])
    # Counts should match across models; if not, take max and print a warning once.
    print(f"[warn] differing 'count' values found for a category: {sorted(vals)}; using max.")
    return int(np.max(vals))

for expt in experiment_types:
    per_model = []
    missing = []

    for m in models:
        p = results_root / m / f"{m}_{expt}_categorical_results.csv"
        if not p.is_file():
            missing.append(str(p))
            continue
        df = pd.read_csv(p)
        # normalize category strings just in case
        if "category" not in df.columns:
            print(f"[warn] no 'category' column in {p}; skipping this file.")
            continue
        df["category"] = df["category"].astype(str).str.strip()
        per_model.append(df.assign(model=m))

    if not per_model:
        print(f"[warn] no inputs found for experiment '{expt}'. Skipping.")
        continue
    if missing:
        print(f"[info] skipped {len(missing)} missing files for '{expt}'. First missing: {missing[0]}")

    cat = pd.concat(per_model, ignore_index=True)

    # Average metrics across models (unweighted mean). Keep one 'count' per category.
    agg_dict = {
        "count": pick_count,
        "accuracy": "mean",
        "macro_f1": "mean",
        "error_rate": "mean",
    }
    
    # Include std columns if they exist in the data
    if "accuracy_std" in cat.columns:
        agg_dict["accuracy_std"] = "mean"
    if "macro_f1_std" in cat.columns:
        agg_dict["macro_f1_std"] = "mean"
    
    agg = cat.groupby("category", as_index=False).agg(agg_dict)

    # Round like your other scripts
    cols_to_round = ["accuracy", "macro_f1", "error_rate"]
    if "accuracy_std" in agg.columns:
        cols_to_round.append("accuracy_std")
    if "macro_f1_std" in agg.columns:
        cols_to_round.append("macro_f1_std")
    
    for col in cols_to_round:
        agg[col] = agg[col].round(4)

    # Put __overall__ first, then sort others by count desc (stable)
    overall = agg[agg["category"] == "__overall__"]
    rest = agg[agg["category"] != "__overall__"].sort_values("count", ascending=False, kind="mergesort")
    out = pd.concat([overall, rest], ignore_index=True)

    out_path = out_dir / f"mean_{expt}_categorical_results.csv"
    out.to_csv(out_path, index=False)
    print(f"[ok] wrote {out_path}")
