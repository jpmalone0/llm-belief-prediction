"""Majority-stance baseline.

Predicts each test belief from the user's overall tendency to agree: if most
of a user's context beliefs are "agree", predict agree, otherwise disagree.
This baseline uses no information about which propositions the user agreed
with, so an LLM that beats it is using more than the user's agree rate.

Usage:
    python models/explore_data/majority_stance_baseline.py [split_file]

split_file defaults to data/derived/ablation_split.pkl (.pkl or .csv).
"""
import sys
from pathlib import Path

import pandas as pd

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from libs.evaluation_metrics import adjusted_macro_f1, parse_stance_labels

DEFAULT_SPLIT = project_root / "data" / "derived" / "ablation_split.pkl"


def load_split(path: Path) -> pd.DataFrame:
    if path.suffix == ".pkl":
        return pd.read_pickle(path)
    return pd.read_csv(path)


def score(labels: pd.Series, preds: pd.Series) -> float:
    """Macro F1 with the repo's metric (no invalid outputs here)."""
    agree = labels == "agree"
    disagree = labels == "disagree"
    tp = int((agree & preds).sum())
    fn = int((agree & ~preds).sum())
    fp = int((disagree & preds).sum())
    tn = int((disagree & ~preds).sum())
    return adjusted_macro_f1(tp, fn, fp, tn, 0, 0)


def main():
    split_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SPLIT
    df = load_split(split_path)
    df["label"] = parse_stance_labels(df)

    context = df[df["belief_type"] == "context"]
    test = df[df["belief_type"] == "test"].copy()

    # Ties and users without context beliefs fall back to the global majority.
    global_agree = (context["label"] == "agree").mean() >= 0.5
    agree_rate = (
        context.assign(is_agree=context["label"] == "agree")
        .groupby("username")["is_agree"]
        .mean()
    )
    test["agree_rate"] = test["username"].map(agree_rate)
    test["pred"] = test["agree_rate"].apply(
        lambda r: global_agree if pd.isna(r) or r == 0.5 else r > 0.5
    )
    test["category"] = test["category"].astype(str).str.strip()

    print(f"Split: {split_path}")
    print(f"Test beliefs: {len(test)}  Users: {test['username'].nunique()}")
    print(f"Test agree share: {(test['label'] == 'agree').mean():.3f}")
    print(f"Global majority class (context): {'agree' if global_agree else 'disagree'}\n")

    always_agree = pd.Series(True, index=test.index)
    print(f"{'Category':<20} {'N':>6} {'Agree':>6} {'Majority':>9} {'AlwaysAgree':>12}")
    print("-" * 57)
    rows = [("__overall__", test)] + [
        (cat, g) for cat, g in sorted(test.groupby("category"), key=lambda x: -len(x[1]))
    ]
    for name, g in rows:
        print(
            f"{name:<20} {len(g):>6} {(g['label'] == 'agree').mean():>6.3f} "
            f"{score(g['label'], g['pred']):>9.3f} "
            f"{score(g['label'], always_agree.loc[g.index]):>12.3f}"
        )


if __name__ == "__main__":
    main()
