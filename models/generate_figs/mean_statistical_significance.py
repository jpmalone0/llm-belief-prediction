#!/usr/bin/env python3

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add project root to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from libs.evaluation_metrics import adjusted_macro_f1, parse_stance_labels
from libs.config_loader import load_config

def load_model_data(config, results_dir):
    """Load individual model predictions, keeping them separate (not averaged)."""
    conditions = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]
    models = config.get('models', [])
    
    if not models:
        print("Error: No models specified in config.")
        sys.exit(1)
    
    print("Loading and aligning individual model data...")
    
    aligned_df = None

    for cond in conditions:
        print(f"Processing condition: {cond}")
        
        for model in models:
            csv_path = results_dir / model / f"{model}_{cond}.csv"
            if not csv_path.is_file():
                print(f"  Warning: Missing file: {csv_path}")
                continue
                
            df = pd.read_csv(csv_path)
            
            # Create ID
            df['id'] = df['username'] + "||" + df['belief_statement']
            df.set_index('id', inplace=True)
            
            # Parse predictions: handle both string "True"/"False" and boolean/numeric
            pred_col = 'prediction' if 'prediction' in df.columns else 'majority_prediction'
            
            # Robust boolean conversion
            pred_map = {
                "true": True, "t": True, "1": True, "1.0": True,
                "false": False, "f": False, "0": False, "0.0": False
            }
            preds = df[pred_col].astype(str).str.lower().map(pred_map)
            
            # Initialize Master DF with labels (only once)
            if aligned_df is None:
                if 'category' in df.columns:
                    df['category'] = df['category'].astype(str).str.strip()
                
                if 'label' not in df.columns:
                    try:
                        df['label'] = parse_stance_labels(df)
                    except:
                        print(f"Could not parse 'label' from {csv_path}")
                        sys.exit(1)
                
                aligned_df = df[['category', 'label']].copy()
            
            # Align predictions to master index
            common_idx = aligned_df.index.intersection(preds.index)
            aligned_df = aligned_df.loc[common_idx]
            preds = preds.loc[common_idx]
            
            # Store individual model predictions
            col_name = f"{model}::{cond}::pred"
            aligned_df[col_name] = preds.astype(float)  # Store as 0.0/1.0 for easy computation

    print(f"Loaded model data. N={len(aligned_df)}, Models={len(models)}")
    return aligned_df, models


def bootstrap_analysis(df, models, n_boot=10000, ci=95):
    """
    Nested bootstrap: for each iteration, resample observations, compute F1 
    per model, then average across models to get mean F1.
    """
    if len(df) == 0:
        return None
        
    n_samples = len(df)
    conditions = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]
    
    # Precompute label arrays
    labels = df['label'].values
    agree_mask = (labels == 'agree')
    disagree_mask = (labels == 'disagree')
    
    # Build prediction matrix for each model/condition
    # Shape: (n_models, n_conditions, n_samples)
    pred_matrices = {}
    for cond in conditions:
        pred_matrices[cond] = np.array([
            df[f"{model}::{cond}::pred"].values for model in models
        ])  # Shape: (n_models, n_samples)
    
    diff_demo_blind = np.zeros(n_boot)
    diff_ctx_demo = np.zeros(n_boot)
    diff_syn_ctx = np.zeros(n_boot)
    
    for b in range(n_boot):
        # Resample observation indices
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        
        # Resampled labels
        agree_boot = agree_mask[indices]
        disagree_boot = disagree_mask[indices]
        
        # Compute mean F1 across models for each condition
        mean_f1 = {}
        for cond in conditions:
            model_f1s = []
            for m_idx, model in enumerate(models):
                preds = pred_matrices[cond][m_idx, indices]
                pred_true = (preds == 1.0)
                pred_false = (preds == 0.0)
                invalid = np.isnan(preds)
                
                tp = (agree_boot & pred_true).sum()
                fp = (disagree_boot & pred_true).sum()
                fn = (agree_boot & pred_false).sum()
                tn = (disagree_boot & pred_false).sum()
                fp_i = (disagree_boot & invalid).sum()
                fn_i = (agree_boot & invalid).sum()
                
                f1 = adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i)
                model_f1s.append(f1)
            
            mean_f1[cond] = np.mean(model_f1s)
        
        # Compute condition differences
        diff_demo_blind[b] = mean_f1["demographics"] - mean_f1["blind"]
        diff_ctx_demo[b] = mean_f1["context_beliefs"] - mean_f1["demographics"]
        diff_syn_ctx[b] = mean_f1["beliefs_demographics"] - mean_f1["context_beliefs"]
        
    def get_stats(boot_data):
        alpha = (100 - ci) / 2
        lower = np.percentile(boot_data, alpha)
        upper = np.percentile(boot_data, 100 - alpha)
        mean_est = np.mean(boot_data)
        is_sig = not (lower <= 0 <= upper)
        return {
            "mean": mean_est, 
            "err_low": mean_est - lower, 
            "err_high": upper - mean_est,
            "ci": (lower, upper),
            "sig": is_sig
        }

    return {
        "demo_vs_blind": get_stats(diff_demo_blind),
        "ctx_vs_demo": get_stats(diff_ctx_demo),
        "syn_vs_ctx": get_stats(diff_syn_ctx)
    }


def main():
    config_path = project_root / "workflow" / "config.yaml"
    config = load_config(config_path)
    results_dir = Path(config['results_directory'])
    
    df_all, models = load_model_data(config, results_dir)
    
    cat_counts = df_all['category'].value_counts()
    top_categories = [c for c in cat_counts.index if c != '__overall__']
    
    print(f"\n--- Running Mean-Model Ablation Analysis (N={len(df_all)}, Models={len(models)}) ---")
    print(f"{'Category':<20} | {'Demo > Blind':<15} | {'Context > Demo':<15} | {'Synergy > Context':<15}")
    print("-" * 75)
    
    plot_data = {
        "names": [],
        "demo_means": [], "demo_errs": [[], []], "demo_sigs": [],
        "ctx_means": [], "ctx_errs": [[], []], "ctx_sigs": [],
        "syn_means": [], "syn_errs": [[], []], "syn_sigs": []
    }

    for cat in top_categories:
        df_cat = df_all[df_all['category'] == cat]
        stats = bootstrap_analysis(df_cat, models, n_boot=10000)
        
        if not stats: continue
        
        def fmt(key):
            s = stats[key]
            star = "*" if s['sig'] and s['mean'] > 0 else ""
            return f"{s['mean']:.3f}{star}"
            
        print(f"{cat:<20} | {fmt('demo_vs_blind'):<15} | {fmt('ctx_vs_demo'):<15} | {fmt('syn_vs_ctx'):<15}")
        
        plot_data["names"].append(cat)
        
        plot_data["demo_means"].append(stats["demo_vs_blind"]["mean"])
        plot_data["demo_errs"][0].append(stats["demo_vs_blind"]["err_low"])
        plot_data["demo_errs"][1].append(stats["demo_vs_blind"]["err_high"])
        plot_data["demo_sigs"].append(stats["demo_vs_blind"]["sig"])

        plot_data["ctx_means"].append(stats["ctx_vs_demo"]["mean"])
        plot_data["ctx_errs"][0].append(stats["ctx_vs_demo"]["err_low"])
        plot_data["ctx_errs"][1].append(stats["ctx_vs_demo"]["err_high"])
        plot_data["ctx_sigs"].append(stats["ctx_vs_demo"]["sig"])
        
        plot_data["syn_means"].append(stats["syn_vs_ctx"]["mean"])
        plot_data["syn_errs"][0].append(stats["syn_vs_ctx"]["err_low"])
        plot_data["syn_errs"][1].append(stats["syn_vs_ctx"]["err_high"])
        plot_data["syn_sigs"].append(stats["syn_vs_ctx"]["sig"])

    print("-" * 75)
    
    plt.rcParams.update({"font.family": "cmr10", "axes.unicode_minus": False, "font.size": 8})
    
    y = np.arange(len(plot_data["names"]))
    names = plot_data["names"]
    
    def plot_single(means, errs, sigs, title, filename_suffix, x_limits):
        fig, ax = plt.subplots(figsize=(3.2, 3.2))
        
        # Plot each point with conditional coloring based on significance
        for i, (mean, err, sig) in enumerate(zip(means, zip(errs[0], errs[1]), sigs)):
            color = 'black' if sig else 'gray'
            ax.errorbar(mean, i, xerr=[[err[0]], [err[1]]], 
                       fmt='o', color=color, capsize=0, elinewidth=0.5, markersize=2)
        
        ax.set_title(title, fontsize=8, pad=10, loc='center')
        ax.set_xlabel(r"$\Delta$ Macro F1")
        ax.axvline(0, color='black', linewidth=0.5, linestyle='-')
        ax.grid(axis='x', linestyle=':', alpha=0.3)
        
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        
        if x_limits:
            ax.set_xlim(x_limits)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        out_path = results_dir / f"figures/mean_ablation_{filename_suffix}.pdf"
        plt.savefig(out_path, format='pdf', bbox_inches='tight')
        print(f"Saved {out_path.name}")
        plt.close(fig)

    # Plot 1: Demographics > Blind
    plot_single(
        plot_data["demo_means"], 
        plot_data["demo_errs"],
        plot_data["demo_sigs"],
        "Relative Macro F1 Gain (Mean):\nDemographics over Blind", 
        "demo_vs_blind",
        x_limits=(-0.31, 0.31) 
    )
    print(f"  Average improvement (Demo > Blind): {np.mean(plot_data['demo_means']):.4f}")

    # Plot 2: Context > Demo
    plot_single(
        plot_data["ctx_means"], 
        plot_data["ctx_errs"],
        plot_data["ctx_sigs"],
        "Relative Macro F1 Gain (Mean):\nContext Beliefs over Demographics", 
        "ctx_vs_demo",
        x_limits=(-0.31, 0.41)
    )
    print(f"  Average improvement (Context > Demo): {np.mean(plot_data['ctx_means']):.4f}")

    # Plot 3: Synergy > Context
    plot_single(
        plot_data["syn_means"], 
        plot_data["syn_errs"],
        plot_data["syn_sigs"],
        "Relative Macro F1 Gain (Mean):\nBeliefs + Demographics over Context Beliefs", 
        "syn_vs_ctx",
        x_limits=(-0.21, 0.21)
    )
    print(f"  Average improvement (Synergy > Context): {np.mean(plot_data['syn_means']):.4f}")

if __name__ == "__main__":
    main()