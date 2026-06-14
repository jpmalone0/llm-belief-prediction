import matplotlib.pyplot as plt
import pandas as pd

def plot_f1_by_bin(metrics_df, labels, save_path):
    metrics_df = metrics_df.dropna(subset=["macro_f1", "bin"])
    metrics_df["bin"] = pd.Categorical(metrics_df["bin"], categories=labels, ordered=True)

    plt.figure(figsize=(10,6))

    for model_name, group in metrics_df.groupby("model"):
        group = group.sort_values("bin")
        plt.plot(group["bin"].astype(str), group["macro_f1"], marker="o", label=model_name)

    plt.title("Macro F1 vs Number of Context Beliefs")
    plt.xlabel("Context Belief Bin")
    plt.ylabel("Macro F1 Score")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(title="Model", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, format='jpg', dpi=300)
    plt.show()
