"""Majority-stance baseline.

Predicts each test belief from the user's overall tendency to agree: if most
of a user's context beliefs are "agree", predict agree, otherwise disagree.
Users with exactly half (or no context beliefs) fall back to the majority
class among all context beliefs. The baseline ignores the content of the
propositions, so a model that beats it uses more than the user's agree rate.
"""
from pathlib import Path

import pandas as pd

from libs.evaluation_metrics import parse_stance_labels


def load_split(path: Path) -> pd.DataFrame:
    """Load the train/test split (.pkl or .csv) with a parsed 'label' column."""
    path = Path(path)
    df = pd.read_pickle(path) if path.suffix == ".pkl" else pd.read_csv(path)
    df["label"] = parse_stance_labels(df)
    return df


def majority_stance_predictions(split: pd.DataFrame) -> pd.DataFrame:
    """Return the test rows, in split order, with 'agree_rate' and 'pred' (bool).

    `split` must have 'username', 'belief_type' and 'label' columns.
    """
    context = split[split["belief_type"] == "context"]
    test = split[split["belief_type"] == "test"].reset_index(drop=True).copy()

    global_agree = bool((context["label"] == "agree").mean() >= 0.5)
    agree_rate = (context["label"] == "agree").groupby(context["username"]).mean()

    test["agree_rate"] = test["username"].map(agree_rate)
    test["pred"] = test["agree_rate"].map(
        lambda r: global_agree if pd.isna(r) or r == 0.5 else bool(r > 0.5)
    )
    return test
