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

def load_ensemble_data(results_dir):
    conditions = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]
    ensemble_dir = results_dir / "ensemble"
    
    print("Loading ensemble data for full ablation...")
    
    aligned_df = None

    for cond in conditions:
        csv_path = ensemble_dir / f"ensemble_{cond}.csv"
        if not csv_path.is_file():
            print(f"Missing file: {csv_path}")
            sys.exit(1)
            
        df = pd.read_csv(csv_path)
        
        # Create ID
        df['id'] = df['username'] + "||" + df['belief_statement']
        df.set_index('id', inplace=True)
        
        # Standardize Category
        if 'category' in df.columns:
            df['category'] = df['category'].astype(str).str.strip()
            
        # Parse Prediction
        # Handle both string "True"/"False" and boolean/numeric
        pred_col = 'majority_prediction' if 'majority_prediction' in df.columns else 'prediction'
        
        # Robust boolean conversion
        pred_map = {
            "true": True, "t": True, "1": True, "1.0": True,
            "false": False, "f": False, "0": False, "0.0": False
        }
        # If already boolean, map might turn them NaN if not handled, so ensure string first
        preds = df[pred_col].astype(str).str.lower().map(pred_map)
        
        # Parse Labels (Truth) - Try to get from file
        if 'label' not in df.columns:
             try:
                 df['label'] = parse_stance_labels(df)
             except:
                 print(f"Could not find or parse 'label' in {csv_path}")
                 sys.exit(1)
                 
        labels = df['label']
        
        # Initialize Master DF
        if aligned_df is None:
            aligned_df = df[['category', 'label']].copy()
        
        # Align
        common_idx = aligned_df.index.intersection(df.index)
        aligned_df = aligned_df.loc[common_idx]
        preds = preds.loc[common_idx]
        
        # Logic Vectors
        agree = (aligned_df['label'] == 'agree')
        disagree = (aligned_df['label'] == 'disagree')
        pred_true = (preds == True)
        pred_false = (preds == False)
        invalid = preds.isna()
        
        prefix = f"ENS::{cond}"
        aligned_df[f"{prefix}::TP"] = (agree & pred_true).astype(np.int8)
        aligned_df[f"{prefix}::FP"] = (disagree & pred_true).astype(np.int8)
        aligned_df[f"{prefix}::FN"] = (agree & pred_false).astype(np.int8)
        aligned_df[f"{prefix}::TN"] = (disagree & pred_false).astype(np.int8)
        aligned_df[f"{prefix}::FP_i"] = (disagree & invalid).astype(np.int8)
        aligned_df[f"{prefix}::FN_i"] = (agree & invalid).astype(np.int8)

    print(f"Loaded ensemble data. N={len(aligned_df)}")
    return aligned_df

def bootstrap_analysis(df, n_boot=10000, ci=95):
    if len(df) == 0:
        return None
        
    n_samples = len(df)
    conditions = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]
    
    col_map = {}
    cols_to_extract = []
    
    for cond in conditions:
        prefix = f"ENS::{cond}"
        mapping = {}
        for metric in ["TP", "FP", "FN", "TN", "FP_i", "FN_i"]:
            col_name = f"{prefix}::{metric}"
            cols_to_extract.append(col_name)
            mapping[metric] = len(cols_to_extract) - 1
        col_map[cond] = mapping
        
    data_matrix = df[cols_to_extract].values

    diff_demo_blind = np.zeros(n_boot)
    diff_ctx_demo = np.zeros(n_boot)
    diff_syn_ctx = np.zeros(n_boot)
    
    for b in range(n_boot):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        sums = data_matrix[indices].sum(axis=0)
        
        f1_scores = {}
        for cond in conditions:
            m = col_map[cond]
            f1 = adjusted_macro_f1(
                sums[m['TP']], sums[m['FN']], sums[m['FP']], sums[m['TN']], 
                sums[m['FP_i']], sums[m['FN_i']]
            )
            f1_scores[cond] = f1
            
        diff_demo_blind[b] = f1_scores["demographics"] - f1_scores["blind"]
        diff_ctx_demo[b]   = f1_scores["context_beliefs"] - f1_scores["demographics"]
        diff_syn_ctx[b]    = f1_scores["beliefs_demographics"] - f1_scores["context_beliefs"]
        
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
    
    df_all = load_ensemble_data(results_dir)
    
    cat_counts = df_all['category'].value_counts()
    top_categories = [c for c in cat_counts.index if c != '__overall__']
    
    print(f"\n--- Running Ensemble Ablation Analysis (N={len(df_all)}) ---")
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
        stats = bootstrap_analysis(df_cat, n_boot=10000)
        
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
    
    def plot_single(means, errs, sigs, title, filename_suffix, x_limits=None):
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
        out_path = results_dir / f"figures/ensemble_ablation_{filename_suffix}.pdf"
        plt.savefig(out_path, format='pdf', bbox_inches='tight')
        print(f"Saved {out_path.name}")
        plt.close(fig)

    # Plot 1: Demographics > Blind
    plot_single(
        plot_data["demo_means"], 
        plot_data["demo_errs"],
        plot_data["demo_sigs"],
        "Relative Macro F1 Gain (Ensemble):\nDemographics over Blind", 
        "demo_vs_blind",
        x_limits=(-0.31, 0.31) 
    )
    print(f"  Average improvement (Demo > Blind): {np.mean(plot_data['demo_means']):.4f}")

    # Plot 2: Context > Demo
    plot_single(
        plot_data["ctx_means"], 
        plot_data["ctx_errs"],
        plot_data["ctx_sigs"],
        "Relative Macro F1 Gain (Ensemble):\nContext Beliefs over Demographics", 
        "ctx_vs_demo",
        x_limits=(-0.31, 0.41)
    )
    print(f"  Average improvement (Context > Demo): {np.mean(plot_data['ctx_means']):.4f}")

    # Plot 3: Synergy > Context
    plot_single(
        plot_data["syn_means"], 
        plot_data["syn_errs"],
        plot_data["syn_sigs"],
        "Relative Macro F1Gain (Ensemble):\nBeliefs + Demographics over Context Beliefs", 
        "syn_vs_ctx",
        x_limits=(-0.21, 0.21)
    )
    print(f"  Average improvement (Synergy > Context): {np.mean(plot_data['syn_means']):.4f}")

if __name__ == "__main__":
    main()