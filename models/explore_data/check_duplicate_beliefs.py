from pathlib import Path
import yaml
import pandas as pd
from libs.evaluation_metrics import tally_responses, adjusted_macro_f1

def main():
    # Load config
    script_dir = Path(__file__).parent
    config_path = Path(script_dir).parent / "workflow/config.yaml"
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)
    
    experiment_type = config['experiment_type']
    results_dir = Path(config['results_directory']) / experiment_type

    all_models_results = []  # Collect for averaging

    for model in config.get('models', []):
        csv_input = results_dir / f"{model}_{experiment_type}.csv"
        if not csv_input.is_file():
            raise FileNotFoundError(f"{csv_input} not found")

        df = pd.read_csv(csv_input)

        if 'context_beliefs' in df.columns:
            df['context_beliefs'] = df['context_beliefs'].apply(
                lambda x: eval(x) if isinstance(x, str) else x
            )

        if 'category' not in df.columns:
            raise ValueError("No 'category' column in CSV")
        religion_rows = df[df['category'].str.lower() == 'religion']

        groups = {
            'god_in_both': religion_rows[
                religion_rows['belief_statement'].str.contains("god", case=False, na=False) &
                religion_rows['context_beliefs'].apply(lambda ctx: any("god" in str(c).lower() for c in ctx))
            ],
            'god_in_test_only': religion_rows[
                religion_rows['belief_statement'].str.contains("god", case=False, na=False) &
                religion_rows['context_beliefs'].apply(lambda ctx: not any("god" in str(c).lower() for c in ctx))
            ],
            'god_in_context_only': religion_rows[
                ~religion_rows['belief_statement'].str.contains("god", case=False, na=False) &
                religion_rows['context_beliefs'].apply(lambda ctx: any("god" in str(c).lower() for c in ctx))
            ],
            'god_in_neither': religion_rows[
                ~religion_rows['belief_statement'].str.contains("god", case=False, na=False) &
                religion_rows['context_beliefs'].apply(lambda ctx: not any("god" in str(c).lower() for c in ctx))
            ],
        }

        model_results = []
        for grp_name, grp_df in groups.items():
            if len(grp_df) == 0:
                model_results.append({'group': grp_name, 'count': 0, 'macro_f1': None})
                continue

            tp, fp, fn, tn, fp_i, fn_i = tally_responses(grp_df)
            model_results.append({
                'group': grp_name,
                'count': len(grp_df),
                'macro_f1': round(adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i), 4)
            })

        model_df = pd.DataFrame(model_results).set_index('group')

        # Weighted averages
        weighted_macro_f1_all = (model_df['macro_f1'] * model_df['count']).sum() / model_df['count'].sum()
        weighted_macro_f1_no_both = (model_df.drop('god_in_both')['macro_f1'] * model_df.drop('god_in_both')['count']).sum() / model_df.drop('god_in_both')['count'].sum()

        # Add rows for weighted averages
        weighted_rows = pd.DataFrame({
            'count': [model_df['count'].sum(), model_df.drop('god_in_both')['count'].sum()],
            'macro_f1': [round(weighted_macro_f1_all, 4), round(weighted_macro_f1_no_both, 4)]
        }, index=['weighted_avg_all', 'weighted_avg_no_god_in_both'])

        model_df = pd.concat([model_df, weighted_rows])

        all_models_results.append(model_df)

        print(f"Model: {model}")
        print(model_df)
        print("\n")

    # Compute averages across models
    combined = pd.concat(all_models_results).drop(['weighted_avg_all', 'weighted_avg_no_god_in_both'], errors='ignore')
    summary = combined.groupby(combined.index).agg({
        'macro_f1': 'mean',
        'count': 'mean'
    })
    summary['macro_f1'] = summary['macro_f1'].round(4)
    summary['count'] = summary['count'].astype(int)

    # Weighted average rows
    weighted_avg_all = (summary['macro_f1'] * summary['count']).sum() / summary['count'].sum()
    weighted_avg_no_both = (summary.drop('god_in_both')['macro_f1'] * summary.drop('god_in_both')['count']).sum() / summary.drop('god_in_both')['count'].sum()

    summary.loc['weighted_avg_all'] = {'macro_f1': round(weighted_avg_all, 4), 'count': summary['count'].sum()}
    summary.loc['weighted_avg_no_god_in_both'] = {'macro_f1': round(weighted_avg_no_both, 4), 'count': summary.drop('god_in_both')['count'].sum()}

    # Reorder rows
    summary = summary.loc[['god_in_both', 'god_in_context_only', 'god_in_neither', 'god_in_test_only', 'weighted_avg_all', 'weighted_avg_no_god_in_both']]

    print("Average across models:")
    print(summary)

if __name__ == "__main__":
    main()
