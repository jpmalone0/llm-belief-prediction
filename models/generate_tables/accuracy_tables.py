#!/usr/bin/env python3
"""Tables S3 and S4: accuracy (± bootstrap SD) by category and condition.

S3 is the mean of the individual models' accuracies; S4 is the accuracy of
the majority vote. Accuracy counts invalid outputs as errors, as in
libs.evaluation_metrics.adjusted_accuracy. The SD comes from a bootstrap
that resamples users (10,000 draws, fixed seed), the same procedure as the
figures; the earlier tables used 100 unseeded resamples of individual beliefs.

Writes LaTeX tabular bodies, meant to replace the tabulars inside the
existing table environments of the supplement:
    <out-dir>/table_s3_accuracy_mean.tex
    <out-dir>/table_s4_accuracy_ensemble.tex
and <out-dir>/accuracy_by_category.csv with every value.

Usage:
    python models/generate_tables/accuracy_tables.py [--results-dir DIR]
        [--split FILE] [--out-dir DIR] [--n-boot 10000] [--seed 42]
"""
import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from libs.baseline import load_split
from libs.bootstrap import cluster_bootstrap
from libs.config_loader import load_config
from libs.results_loader import CONDITIONS, load_predictions

OVERALL = "__overall__"
OVERALL_LABEL = "Combined"   # matches the bottom row of Tables S1 and S2
CATEGORY_LABELS = {"Places-Travel": "Places/Travel"}
HEADERS = ["Blind", "Dem.", "Con. Beliefs", "Beliefs + Dem."]
OUTPUTS = {"mean": "table_s3_accuracy_mean.tex", "ensemble": "table_s4_accuracy_ensemble.tex"}
# Captions for the supplement, written as a comment at the top of each table file.
CAPTIONS = {
    "mean": ("The mean accuracy across the nine LLMs (± standard deviation of the mean, "
             "estimated by a bootstrap over users with 10,000 resamples) on different "
             "categories of the belief prediction task. Column names correspond to the "
             "experiment settings used (blind, demographics, context beliefs, and "
             "demographics plus beliefs). Bold text indicates the best performer out of "
             "each category's respective prompt settings."),
    "ensemble": ("The accuracy of the majority vote of the nine LLMs (± standard deviation, "
                 "estimated by a bootstrap over users with 10,000 resamples) on different "
                 "categories of the belief prediction task. Column names correspond to the "
                 "experiment settings used (blind, demographics, context beliefs, and "
                 "demographics plus beliefs). Bold text indicates the best performer out of "
                 "each category's respective prompt settings."),
}


def compute(test: pd.DataFrame, preds: dict, agg: str, n_boot: int, seed: int) -> pd.DataFrame:
    is_agree = (test["label"] == "agree").to_numpy()
    users = test["username"].to_numpy()
    categories = test["category"].astype(str).str.strip().to_numpy()
    order = pd.Series(categories).value_counts().index.tolist()   # as in Tables S1-S2

    rows = []
    for name, mask in [(c, categories == c) for c in order] + [(OVERALL, np.ones(len(test), bool))]:
        for cond in CONDITIONS:
            r = cluster_bootstrap(is_agree[mask], users[mask], preds[cond][mask],
                                  metric="accuracy", n_boot=n_boot, seed=seed)
            rows.append({"aggregation": agg, "category": name, "condition": cond,
                         "n": int(mask.sum()), "n_users": r["n_clusters"],
                         "accuracy": r["score"], "sd": r["sd"]})
    return pd.DataFrame(rows)


def to_latex(df: pd.DataFrame) -> str:
    """Tabular in the layout of supp.tex: a rotated "Category" label spans the rows."""
    names = list(df["category"].unique())
    n_cat = sum(name != OVERALL for name in names)
    lines = [r"\begin{tabular}{c l cccc }", r"    \toprule",
             "    & & " + " & ".join(HEADERS) + r"\\", r"    \midrule",
             rf"    \multirow{{{n_cat}}}{{*}}{{\rotatebox{{90}}{{Category}}}}"]
    for name in names:
        sub = df[df["category"] == name].set_index("condition").loc[CONDITIONS]
        best = sub["accuracy"].round(3).max()
        cells = []
        for cond in CONDITIONS:
            acc, sd = 100 * sub.loc[cond, "accuracy"], 100 * sub.loc[cond, "sd"]
            cell = f"{acc:.1f} $\\pm$ {sd:.1f}"
            if round(sub.loc[cond, "accuracy"], 3) == best:
                cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        label = (rf"\textbf{{{OVERALL_LABEL}}}" if name == OVERALL
                 else CATEGORY_LABELS.get(name, name))
        lines.append(f"    & {label:<13} & " + " & ".join(cells) + r"\\")
    lines += [r"    \bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    config = load_config(project_root / "workflow" / "config.yaml")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path(config["results_directory"]))
    parser.add_argument("--split", type=Path,
                        default=project_root / "data" / "derived" / "ablation_split.pkl")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="defaults to <results-dir>/tables")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(args.split)
    test = split[split["belief_type"] == "test"].reset_index(drop=True)

    frames = []
    for agg, filename in OUTPUTS.items():
        preds = load_predictions(args.results_dir, config["models"], agg, test)
        df = compute(test, preds, agg, args.n_boot, args.seed)
        caption = "\n".join("% " + line for line in textwrap.wrap(CAPTIONS[agg], 90))
        header = f"% Generated by models/generate_tables/accuracy_tables.py\n% Caption:\n{caption}\n"
        (out_dir / filename).write_text(header + to_latex(df))
        print(f"Saved {out_dir / filename}")
        frames.append(df)
    pd.concat(frames).to_csv(out_dir / "accuracy_by_category.csv", index=False)
    print(f"Saved {out_dir / 'accuracy_by_category.csv'}")


if __name__ == "__main__":
    main()
