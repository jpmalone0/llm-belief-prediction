"""Print macro F1 of the majority-stance baseline, overall and by category.

Usage:
    python models/explore_data/majority_stance_baseline.py [split_file]

split_file defaults to data/derived/ablation_split.pkl (.pkl or .csv).
See libs/baseline.py for the definition of the baseline.
"""
import sys
from pathlib import Path

import pandas as pd

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from libs.baseline import load_split, majority_stance_predictions
from libs.evaluation_metrics import adjusted_macro_f1

DEFAULT_SPLIT = project_root / "data" / "derived" / "ablation_split.pkl"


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
    test = majority_stance_predictions(load_split(split_path))
    test["category"] = test["category"].astype(str).str.strip()

    print(f"Split: {split_path}")
    print(f"Test beliefs: {len(test)}  Users: {test['username'].nunique()}")
    print(f"Test agree share: {(test['label'] == 'agree').mean():.3f}\n")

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
