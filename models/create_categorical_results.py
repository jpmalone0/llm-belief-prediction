import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
from libs.evaluation_metrics import tally_responses, adjusted_accuracy, adjusted_macro_f1, error_rate
import pandas as pd
import numpy as np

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
        tp, fp, fn, tn, fp_i, fn_i = tally_responses(sample)
        
        acc = adjusted_accuracy(tp, tn, fp, fn, fp_i, fn_i)
        f1 = adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i)
        
        accuracies.append(acc)
        macro_f1s.append(f1)
    
    return np.std(accuracies), np.std(macro_f1s)

def main():
    script_dir = Path(__file__).parent
    config_path = script_dir.parent / "workflow" / "config.yaml"
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    
    # Process all conditions
    conditions = ['blind', 'demographics', 'context_beliefs', 'beliefs_demographics']
    results_dir = Path(config['results_directory'])
    
    for model in config.get('models', []):
        for experiment_type in conditions:
            csv_input = results_dir / f"{model}/{model}_{experiment_type}.csv"

            if not csv_input.is_file():
                print(f"Skipping {csv_input} (not found)")
                continue

            print(f"Processing {model} - {experiment_type}...")
            df = pd.read_csv(csv_input)
            rows = []

            # overall metrics
            tp, fp, fn, tn, fp_i, fn_i = tally_responses(csv_input)
            acc_std, f1_std = bootstrap_std(df)
            rows.append({
                'category': '__overall__',
                'count': len(df),
                'accuracy':     round(adjusted_accuracy(tp, tn, fp, fn, fp_i, fn_i), 4),
                'accuracy_std': round(acc_std, 4),
                'macro_f1':     round(adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i), 4),
                'macro_f1_std': round(f1_std, 4),
                'error_rate':   round(error_rate(tp, fn, fp, tn, fp_i, fn_i), 4),
            })

            if 'category' in df.columns:
                for cat in sorted(df['category'].unique()):
                    sub = df[df['category'] == cat]
                    tp_c, fp_c, fn_c, tn_c, fp_i_c, fn_i_c = tally_responses(sub)
                    acc_std_c, f1_std_c = bootstrap_std(sub)

                    rows.append({
                        'category':     cat,
                        'count':        len(sub),
                        'accuracy':     round(adjusted_accuracy(tp_c, tn_c, fp_c, fn_c, fp_i_c, fn_i_c), 4),
                        'accuracy_std': round(acc_std_c, 4),
                        'macro_f1':     round(adjusted_macro_f1(tp_c, fn_c, fp_c, tn_c, fp_i_c, fn_i_c), 4),
                        'macro_f1_std': round(f1_std_c, 4),
                        'error_rate':   round(error_rate(tp_c, fn_c, fp_c, tn_c, fp_i_c, fn_i_c), 4),
                    })

            out_df = pd.DataFrame(rows)
            csv_output = results_dir / f"{model}/{model}_{experiment_type}_categorical_results.csv"
            csv_output.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(csv_output, index=False)

            print(f"Saved to {csv_output}")
        
if __name__ == "__main__":
    main()