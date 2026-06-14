from pathlib import Path
import pandas as pd
import numpy as np
import sys
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]  # repo root
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from libs import data_loader, evaluation_metrics, config_loader

# --- Load config ---
script_dir = Path(__file__).parent
config_path = script_dir.parent.parent / "workflow/config.yaml"
config = config_loader.load_config(config_file=config_path)

results_dir = Path(config['results_directory'])
models = config.get('models', [])

# --- Load predictions from each model ---
preds = []
labels = None
categories = None

for model_name in models:
    model_file = results_dir / model_name / f"{model_name}_{config['experiment_type']}.csv"
    df = data_loader.load_model_csv(model_file)
    
    if 'context_beliefs' in df.columns:
        s = df["context_beliefs"].fillna("[]").astype(str)
        df["num_context_beliefs"] = s.str.count(",") + (s.str.strip() != "[]").astype(int)
    else:
        df["num_context_beliefs"] = 0 


    # Extract label from belief_statement
    if labels is None:
        labels = (
            df['belief_statement']
              .str.partition(':')[0]
              .str.lstrip('I ')
              .str.lower()
              .str.split().str[0]
              .map(lambda x: True if x == 'agree' else False)
        ).reset_index(drop=True)
        
        # Save categories for later splitting
        categories = df['category'].reset_index(drop=True)
    
    # Convert predictions to boolean
    preds.append(df["prediction"].map(lambda x: True if str(x).lower()=='true' else False).reset_index(drop=True).rename(model_name))

# Combine predictions
preds_df = pd.concat(preds, axis=1)
preds_df['label'] = labels
preds_df['category'] = categories

# --- Majority vote ---
def majority_vote(row):
    votes = row[models].tolist()
    count_true = votes.count(True)
    count_false = votes.count(False)
    if count_true > count_false:
        return True
    elif count_false > count_true:
        return False
    else:
        return False  # arbitrary tiebreaker

preds_df['ensemble_pred'] = preds_df.apply(majority_vote, axis=1)

def bootstrap_std(df_subset, n_iterations=100):
    """Calculate bootstrap standard deviation for accuracy and macro_f1."""
    if len(df_subset) < 2:
        return 0.0, 0.0  # Not enough data for std
    
    accuracies = []
    macro_f1s = []
    
    for _ in range(n_iterations):
        # Bootstrap resample
        sample = df_subset.sample(n=len(df_subset), replace=True)
        
        # Calculate metrics for this sample
        tp, fp, fn, tn, fp_i, fn_i = evaluation_metrics.tally_responses(
            pd.DataFrame({
                "prediction": sample["ensemble_pred"],
                "belief_statement": sample["label"].map(lambda x: "agree" if x else "disagree")
            })
        )
        
        acc = evaluation_metrics.adjusted_accuracy(tp, tn, fp, fn, fp_i, fn_i)
        f1 = evaluation_metrics.adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i)
        
        accuracies.append(acc)
        macro_f1s.append(f1)
    
    return np.std(accuracies), np.std(macro_f1s)

# --- Compute categorical metrics ---
rows = []

# Overall
tp, fp, fn, tn, fp_i, fn_i = evaluation_metrics.tally_responses(
    pd.DataFrame({
        "prediction": preds_df["ensemble_pred"],
        "belief_statement": preds_df["label"].map(lambda x: "agree" if x else "disagree")
    })
)
acc_std, f1_std = bootstrap_std(preds_df)
rows.append({
    'category': '__overall__',
    'count': len(preds_df),
    'accuracy': round(evaluation_metrics.adjusted_accuracy(tp, tn, fp, fn, fp_i, fn_i), 4),
    'accuracy_std': round(acc_std, 4),
    'macro_f1': round(evaluation_metrics.adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i), 4),
    'macro_f1_std': round(f1_std, 4),
    'error_rate': round(evaluation_metrics.error_rate(tp, fn, fp, tn, fp_i, fn_i), 4)
})

preds_df['category'] = preds_df['category'].fillna('__unknown__')

# Now iterate over sorted categories safely
for cat in sorted(preds_df['category'].unique()):
    sub = preds_df[preds_df['category'] == cat]
    tp_c, fp_c, fn_c, tn_c, fp_i_c, fn_i_c = evaluation_metrics.tally_responses(
        pd.DataFrame({
            "prediction": sub["ensemble_pred"],
            "belief_statement": sub["label"].map(lambda x: "agree" if x else "disagree")
        })
    )
    acc_std_c, f1_std_c = bootstrap_std(sub)
    rows.append({
        'category': cat,
        'count': len(sub),
        'accuracy': round(evaluation_metrics.adjusted_accuracy(tp_c, tn_c, fp_c, fn_c, fp_i_c, fn_i_c), 4),
        'accuracy_std': round(acc_std_c, 4),
        'macro_f1': round(evaluation_metrics.adjusted_macro_f1(tp_c, fn_c, fp_c, tn_c, fp_i_c, fn_i_c), 4),
        'macro_f1_std': round(f1_std_c, 4),
        'error_rate': round(evaluation_metrics.error_rate(tp_c, fn_c, fp_c, tn_c, fp_i_c, fn_i_c), 4)
    })

# --- Save CSV ---
out_df = pd.DataFrame(rows)
out_df = out_df.sort_values("count", ascending=False).reset_index(drop=True)
csv_output = results_dir / "category_results" / f"ensemble_{config['experiment_type']}_categorical_results.csv"
csv_output.parent.mkdir(parents=True, exist_ok=True)
out_df.to_csv(csv_output, index=False)

print(f"Saved ensemble categorical metrics to {csv_output}")
