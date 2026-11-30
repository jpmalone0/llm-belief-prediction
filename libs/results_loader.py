"""Load per-row model predictions aligned with the split's test rows.

Every result file (one per model and condition, plus the ensemble files)
lists the test beliefs in the same order as the split, so rows are aligned by
position. check_alignment() verifies this and fails loudly if it ever breaks.
(username, belief_statement) is not a unique key: some users took the same
stance on the same proposition in several debates.
"""
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]


def parse_predictions(series: pd.Series) -> np.ndarray:
    """'True'/'False' -> 1.0/0.0; anything else (parse errors) -> NaN."""
    mapping = {"true": 1.0, "false": 0.0}
    return series.astype(str).str.strip().str.lower().map(mapping).to_numpy(dtype=float)


def check_alignment(df: pd.DataFrame, test: pd.DataFrame, path: Path) -> None:
    """Result files share the split's row order; fail loudly if not."""
    same = (
        len(df) == len(test)
        and (df["username"].to_numpy() == test["username"].to_numpy()).all()
        and (df["belief_statement"].to_numpy() == test["belief_statement"].to_numpy()).all()
    )
    if not same:
        raise ValueError(f"Rows in {path} are not in the same order as the split's test rows")


def load_predictions(results_dir: Path, models: list, agg: str, test: pd.DataFrame) -> dict:
    """Return {condition: array (n_rows, n_models)}.

    agg='mean' gives one column per model; agg='ensemble' gives one column,
    the majority vote.
    """
    preds = {}
    for cond in CONDITIONS:
        if agg == "ensemble":
            path = results_dir / "ensemble" / f"ensemble_{cond}.csv"
            df = pd.read_csv(path, usecols=["username", "belief_statement", "majority_prediction"])
            check_alignment(df, test, path)
            preds[cond] = parse_predictions(df["majority_prediction"])[:, None]
        elif agg == "mean":
            cols = []
            for model in models:
                path = results_dir / model / f"{model}_{cond}.csv"
                df = pd.read_csv(path, usecols=["username", "belief_statement", "prediction"])
                check_alignment(df, test, path)
                cols.append(parse_predictions(df["prediction"]))
            preds[cond] = np.column_stack(cols)
        else:
            raise ValueError(f"Unknown aggregation {agg!r}")
    return preds
