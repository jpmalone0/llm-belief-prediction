from libs.evaluation_metrics import tally_responses, adjusted_accuracy, adjusted_macro_f1, error_rate

def compute_metrics_by_bin(df, model_name, bins, labels):
    metrics_list = []

    # Bin by number of context beliefs
    df["bin"] = pd.cut(df["num_context_beliefs"], bins=bins, labels=labels, right=True)

    for label in labels:
        bin_df = df[df["bin"] == label]
        if bin_df.empty:
            continue

        tp, fp, fn, tn, fp_i, fn_i = tally_responses(bin_df)

        metrics_list.append({
            "model": model_name,
            "bin": label,
            "num_examples": len(bin_df),
            "accuracy": adjusted_accuracy(tp, tn, fp, fn, fp_i, fn_i),
            "macro_f1": adjusted_macro_f1(tp, fn, fp, tn, fp_i, fn_i),
            "error_rate": error_rate(tp, fn, fp, tn, fp_i, fn_i),
        })

    return metrics_list
