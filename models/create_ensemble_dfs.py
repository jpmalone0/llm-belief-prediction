#!/usr/bin/env python3
"""
Ensemble Generator (Strict Replica of Trusted Logic)
----------------------------------------------------
Generates 4 ensemble CSV files by:
1. Aligning models via Index (pd.concat) - mirroring your 'categorical results' script.
2. explicitly parsing the 'label' from the belief statement text.
3. Computing majority vote (Ties = False).
"""

import sys
import yaml
import pandas as pd
from pathlib import Path

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent

def load_config():
    config_path = project_root / "workflow" / "config.yaml"
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        sys.exit(1)
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_label_from_text(df):
    """
    Exact replica of the label parsing logic from the trusted script.
    """
    if 'belief_statement' not in df.columns:
        return None
    
    # Logic from your snippet:
    # df['belief_statement'].str.partition(':')[0].str.lstrip('I ').str.lower().str.split().str[0].map(...)
    return (
        df['belief_statement']
        .str.partition(':')[0]
        .str.lstrip('I ')
        .str.lower()
        .str.split().str[0]
        .map(lambda x: "agree" if x == 'agree' else "disagree") 
        # Note: Your script mapped to True/False. 
        # We map to 'agree'/'disagree' to match the 'label' column convention 
        # expected by the stats script (which looks for text labels).
    )

def main():
    # 1. Setup
    config = load_config()
    results_root = Path(config['results_directory'])
    ensemble_dir = results_root / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    
    models = config.get('models', [])
    conditions = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]

    print(f"Found {len(models)} models.")
    print(f"Output directory: {ensemble_dir}")

    # 2. Process each condition
    for condition in conditions:
        print(f"\n--- Processing Condition: {condition} ---")
        
        preds_list = []
        base_df = None
        
        # Load all models for this condition
        for model in models:
            model_path = results_root / model / f"{model}_{condition}.csv"
            
            if not model_path.exists():
                print(f"  [Skipping] Missing: {model}")
                continue
                
            # Load CSV
            df = pd.read_csv(model_path)
            
            # Standardize strings
            if 'category' in df.columns:
                df['category'] = df['category'].astype(str).str.strip()
            
            # 1. Establish Base DataFrame (Metadata) from the first model
            if base_df is None:
                # Keep metadata columns
                # We need username, belief_statement, category for the output
                cols_to_keep = ['username', 'debate_title', 'belief_statement', 'category']
                # Add demographics if they exist
                demo_cols = ['description', 'gender', 'education', 'ethnicity', 'income', 
                             'political_ideology', 'relationship', 'religious_ideology']
                cols_to_keep += [c for c in demo_cols if c in df.columns]
                
                base_df = df[cols_to_keep].copy()
                
                # REPLICATE TRUSTED LOGIC: Generate Label from Text
                base_df['label'] = parse_label_from_text(df)
                
                print(f"  [Base] Established using {model} (N={len(base_df)})")
            
            # 2. Extract Prediction (Boolean)
            # Map string "true"/"false" to boolean
            p = df['prediction'].astype(str).str.lower().map({
                'true': True, 'false': False, 'nan': False
            }).fillna(False)
            
            p.name = model
            preds_list.append(p)

        # 3. Aggregate
        if base_df is not None and preds_list:
            # Concat strictly by index (Axis 1), matching your trusted script
            preds_df = pd.concat(preds_list, axis=1)
            
            # Check alignment (sanity check)
            if len(preds_df) != len(base_df):
                print(f"  [Error] Row count mismatch! Base: {len(base_df)}, Preds: {len(preds_df)}")
                continue

            print(f"  Voting across {len(preds_list)} models...")

            # 4. Majority Vote Logic
            # Count Trues and Falses
            # sum(axis=1) treats True as 1, False as 0
            count_true = preds_df.sum(axis=1)
            count_total = preds_df.count(axis=1) # Counts non-NA
            count_false = count_total - count_true
            
            # Strict Majority: True > False
            majority_bool = count_true > count_false
            
            # Attach to Base DF
            final_df = base_df.copy()
            final_df['majority_prediction'] = majority_bool
            
            # Also attach individual model predictions for completeness
            final_df = pd.concat([final_df, preds_df], axis=1)

            # Save
            out_file = ensemble_dir / f"ensemble_{condition}.csv"
            final_df.to_csv(out_file, index=False)
            print(f"  [Saved] {out_file} (Shape: {final_df.shape})")
            
        else:
            print(f"  [Warning] Failed to generate {condition}")

    print("\nDone.")

if __name__ == "__main__":
    main()