#!/usr/bin/env python3
"""Macro F1 by category and condition, split by domain type.

Replaces the stacked bar figures (Figures 2 and 3). For each category, a
horizontal lollipop shows the macro F1 of every prompt condition, and a tick
marks the majority-stance baseline. Categories are split into two panels by a
fixed classification (DOMAIN_GROUPS) defined before plotting, not by the
results: identity-linked domains and other domains. The figure shows point
estimates only. The paired user-level bootstrap (best condition with prior
stances vs. baseline) is still computed and written to the CSV, but it does
not affect the figure.

    --agg mean      mean of the individual models (Figure 2)
    --agg ensemble  majority vote of the models (Figure 3)
    --agg both      both figures (default)

Each panel is saved as its own PDF (<stem>_identity_linked.pdf and
<stem>_other.pdf), and every number drawn is written to <stem>.csv.

Usage:
    python models/generate_figs/category_dotplot_fig.py [--agg both]
        [--results-dir DIR] [--split FILE] [--out-dir DIR]
        [--n-boot 10000] [--seed 42] [--correction none|holm]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from libs.baseline import load_split, majority_stance_predictions
from libs.bootstrap import holm_adjust, method_score, paired_cluster_bootstrap
from libs.bootstrap import cluster_counts, confusion_indicators
from libs.config_loader import load_config

CONDITIONS = ["blind", "demographics", "context_beliefs", "beliefs_demographics"]
STANCE_CONDITIONS = ["context_beliefs", "beliefs_demographics"]
OVERALL = "__overall__"

# Monochrome styling, kept from the original figures; markers tell the
# conditions apart in print.
STYLE = {
    "blind":                {"label": "Blind",                  "color": "black",      "marker": "o"},
    "demographics":         {"label": "Demographics",           "color": "slategrey",  "marker": "s"},
    "context_beliefs":      {"label": "Context beliefs",        "color": "dimgray",    "marker": "^"},
    "beliefs_demographics": {"label": "Beliefs + Demographics", "color": "lightgrey",  "marker": "D"},
}
CATEGORY_LABELS = {OVERALL: "Overall", "Places-Travel": "Places/Travel"}
CHANCE = 0.5          # stems start here: roughly the macro F1 of random guessing
XLIM = (0.30, 0.75)   # shared by both figures so they can be compared directly
SHOW_COUNTS = True    # append the number of test beliefs to each category label
# Domain classification, fixed independently of the results. Identity-linked:
# categories whose debates mainly or often concern contested political,
# religious or moral questions tied to group identity. Core: Politics,
# Religion, Society, Philosophy, Economics. Also included because they carry
# many such debates: Science (evolution, climate change), Health (abortion,
# drug policy, vaccines), Education (religion and curricula in schools) and
# News (current political events).
IDENTITY_LINKED = {"Politics", "Religion", "Society", "Philosophy", "Economics",
                   "Science", "Health", "Education", "News"}
OTHER = {"Miscellaneous", "People", "Technology", "Entertainment", "Sports", "Games",
         "Funny", "Arts", "Music", "Movies", "TV", "Places-Travel", "Cars", "Fashion"}
PANELS = (  # (group, file suffix, title); same title pattern as Figure 4
    ("identity_linked", "identity_linked", "Macro F1 by Category ({agg}):\nIdentity-Linked Domains"),
    ("other", "other", "Macro F1 by Category ({agg}):\nOther Domains"),
)
AGG_NAMES = {"mean": "Mean", "ensemble": "Ensemble"}
BASELINE_STYLE = {"color": "black", "linewidth": 0.8, "label": "Majority-stance baseline"}
# Shared with the Figure 4 scripts (mean/ensemble_statistical_significance.py).
RC_PARAMS = {"font.family": "cmr10", "axes.unicode_minus": False, "font.size": 8,
             "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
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
    """Return {condition: array (n_rows, n_models)}; one column for the ensemble."""
    preds = {}
    for cond in CONDITIONS:
        if agg == "ensemble":
            path = results_dir / "ensemble" / f"ensemble_{cond}.csv"
            df = pd.read_csv(path, usecols=["username", "belief_statement", "majority_prediction"])
            check_alignment(df, test, path)
            preds[cond] = parse_predictions(df["majority_prediction"])[:, None]
        else:
            cols = []
            for model in models:
                path = results_dir / model / f"{model}_{cond}.csv"
                df = pd.read_csv(path, usecols=["username", "belief_statement", "prediction"])
                check_alignment(df, test, path)
                cols.append(parse_predictions(df["prediction"]))
            preds[cond] = np.column_stack(cols)
    return preds


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def observed_score(is_agree: np.ndarray, preds: np.ndarray) -> float:
    counts = confusion_indicators(is_agree, preds).sum(axis=0)
    return float(method_score(counts))


def analyze(test: pd.DataFrame, preds: dict, n_boot: int, seed: int, correction: str) -> pd.DataFrame:
    is_agree = (test["label"] == "agree").to_numpy()
    baseline = test["pred"].to_numpy(dtype=float)
    users = test["username"].to_numpy()
    categories = test["category"].astype(str).str.strip().to_numpy()

    groups = [(OVERALL, np.ones(len(test), dtype=bool))]
    groups += [(c, categories == c) for c in sorted(set(categories))]

    rows = []
    for name, mask in groups:
        row = {"category": name, "n": int(mask.sum()), "n_users": int(len(set(users[mask])))}
        for cond in CONDITIONS:
            row[f"f1_{cond}"] = observed_score(is_agree[mask], preds[cond][mask])
        row["f1_baseline"] = observed_score(is_agree[mask], baseline[mask])

        best = max(STANCE_CONDITIONS, key=lambda c: row[f"f1_{c}"])
        test_result = paired_cluster_bootstrap(
            is_agree[mask], users[mask], preds[best][mask], baseline[mask],
            n_boot=n_boot, seed=seed,
        )
        row.update({
            "best_stance_condition": best,
            "diff_vs_baseline": test_result["diff"],
            "ci_low": test_result["ci_low"],
            "ci_high": test_result["ci_high"],
            "p": test_result["p"],
        })
        rows.append(row)

    out = pd.DataFrame(rows)
    is_cat = out["category"] != OVERALL
    out["p_holm"] = np.nan
    out.loc[is_cat, "p_holm"] = holm_adjust(out.loc[is_cat, "p"])
    if correction == "holm":
        out["beats_baseline"] = (out["diff_vs_baseline"] > 0) & (out["p_holm"] < 0.05)
        out.loc[~is_cat, "beats_baseline"] = out.loc[~is_cat, "ci_low"] > 0
    else:
        out["beats_baseline"] = out["ci_low"] > 0
    scores = out[[f"f1_{c}" for c in CONDITIONS]]
    out["best_overall_condition"] = scores.idxmax(axis=1).str[3:]
    out["any_above_baseline"] = scores.max(axis=1) > out["f1_baseline"]
    out["domain_group"] = out["category"].map(domain_group)
    return out


def domain_group(category: str) -> str:
    """Panel for a category; Overall goes at the top of the first panel."""
    if category == OVERALL or category in IDENTITY_LINKED:
        return "identity_linked"
    if category in OTHER:
        return "other"
    raise ValueError(f"Category {category!r} is not in IDENTITY_LINKED or OTHER")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def category_label(row) -> str:
    name = CATEGORY_LABELS.get(row["category"], row["category"])
    return f"{name} ({row['n']:,})" if SHOW_COUNTS else name


def panel_order(df: pd.DataFrame) -> pd.DataFrame:
    """Overall first (if present), then categories by their best macro F1."""
    best = df[[f"f1_{c}" for c in CONDITIONS]].max(axis=1)
    df = df.assign(_best=best, _overall=df["category"] == OVERALL)
    return df.sort_values(["_overall", "_best"], ascending=[False, False])


def draw_panel(ax, df: pd.DataFrame, title: str) -> None:
    offsets = np.linspace(0.27, -0.27, len(CONDITIONS))
    df = panel_order(df)
    for i, (_, row) in enumerate(df.iterrows()):
        y0 = -i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color="0.96", zorder=0, linewidth=0)
        for cond, dy in zip(CONDITIONS, offsets):
            s = STYLE[cond]
            x = row[f"f1_{cond}"]
            stem = "0.65" if cond == "beliefs_demographics" else s["color"]  # lightgrey is too faint
            ax.plot([CHANCE, x], [y0 + dy] * 2, color=stem, linewidth=0.8, zorder=1)
            ax.plot(x, y0 + dy, marker=s["marker"], markersize=3.6, color=s["color"],
                    markeredgecolor="black", markeredgewidth=0.4, linestyle="none", zorder=2)
        # Majority-stance baseline: a tick spanning the category's row.
        b = row["f1_baseline"]
        ax.plot([b, b], [y0 - 0.42, y0 + 0.42], color=BASELINE_STYLE["color"],
                linewidth=BASELINE_STYLE["linewidth"], solid_capstyle="butt", zorder=3)
    if (df["category"] == OVERALL).any():
        ax.axhline(-0.5, color="black", linewidth=0.5)

    ax.set_yticks(-np.arange(len(df)))
    ax.set_yticklabels([category_label(r) for _, r in df.iterrows()])
    ax.set_ylim(-len(df) + 0.5, 0.5)
    ax.axvline(CHANCE, color="black", linewidth=0.6)
    ax.set_title(title, fontsize=8, pad=10, loc="center")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_panel(df: pd.DataFrame, title: str, out_path: Path) -> None:
    """One panel per PDF, so each can be placed as its own subfigure."""
    plt.rcParams.update(RC_PARAMS)
    scores = df[[f"f1_{c}" for c in CONDITIONS]]
    if len(df) and (scores.min().min() < XLIM[0] or scores.max().max() > XLIM[1]):
        raise ValueError(f"Scores fall outside XLIM {XLIM}; widen it")

    fig_height = 0.34 * max(len(df), 1) + 1.0
    fig, ax = plt.subplots(figsize=(5.5, fig_height))
    draw_panel(ax, df, title)
    ax.set_xlim(*XLIM)
    ax.set_xlabel("Macro F1 score")

    # Legend sits just above the two-line panel title.
    handles = [Line2D([], [], marker=STYLE[c]["marker"], color=STYLE[c]["color"],
                      markeredgecolor="black", markeredgewidth=0.4, markersize=4.5,
                      linewidth=0.8, label=STYLE[c]["label"]) for c in CONDITIONS]
    handles.append(Line2D([], [], marker="|", markersize=8, linestyle="none",
                          color=BASELINE_STYLE["color"],
                          markeredgewidth=BASELINE_STYLE["linewidth"],
                          label=BASELINE_STYLE["label"]))
    top_edge = ax.get_position().y1 + 0.45 / fig_height
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, top_edge), handletextpad=0.4, columnspacing=1.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot(results: pd.DataFrame, agg: str, out_dir: Path, stem: str) -> list:
    """Write one PDF per domain group (see PANELS); return the paths."""
    paths = []
    for group, suffix, title in PANELS:
        path = out_dir / f"{stem}_{suffix}.pdf"
        plot_panel(results[results["domain_group"] == group],
                   title.format(agg=AGG_NAMES[agg]), path)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
def summarize(results: pd.DataFrame, agg: str) -> None:
    print(f"\n=== {agg}: best stance condition vs. majority-stance baseline ===")
    print(f"{'Category':<16}{'n':>6}{'users':>6}{'best':>7}{'base':>7}{'diff':>7}"
          f"{'95% CI':>17}{'p':>7}{'p_holm':>8}  beats")
    for _, r in panel_order(results).iterrows():
        best = r[f"f1_{r['best_stance_condition']}"]
        print(f"{CATEGORY_LABELS.get(r['category'], r['category']):<16}{r['n']:>6}{r['n_users']:>6}"
              f"{best:>7.3f}{r['f1_baseline']:>7.3f}{r['diff_vs_baseline']:>+7.3f}"
              f"  [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]{r['p']:>7.3f}"
              f"{r['p_holm']:>8.3f}  {'yes' if r['beats_baseline'] else 'no'}")
    is_cat = results["category"] != OVERALL
    n_cat = is_cat.sum()
    n_yes = (results["beats_baseline"] & is_cat).sum()
    print(f"Categories beating the baseline (bootstrap, CSV only): {n_yes}/{n_cat}")
    for group, _, _ in PANELS:
        in_group = is_cat & (results["domain_group"] == group)
        beats = (in_group & results["beats_baseline"]).sum()
        above = (in_group & results["any_above_baseline"]).sum()
        print(f"  {group}: {in_group.sum()} categories; any condition above baseline "
              f"{above}; beat baseline (bootstrap) {beats}")


def main():
    config = load_config(project_root / "workflow" / "config.yaml")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agg", choices=["mean", "ensemble", "both"], default="both")
    parser.add_argument("--results-dir", type=Path, default=Path(config["results_directory"]))
    parser.add_argument("--split", type=Path,
                        default=project_root / "data" / "derived" / "ablation_split.pkl")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="defaults to <results-dir>/figures")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--correction", choices=["none", "holm"], default="none")
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    test = majority_stance_predictions(load_split(args.split))
    aggs = ["mean", "ensemble"] if args.agg == "both" else [args.agg]

    for agg in aggs:
        preds = load_predictions(args.results_dir, config["models"], agg, test)
        results = analyze(test, preds, args.n_boot, args.seed, args.correction)
        stem = f"category_dotplot_{agg}"
        results.to_csv(out_dir / f"{stem}.csv", index=False)
        paths = plot(results, agg, out_dir, stem)
        summarize(results, agg)
        for path in paths + [out_dir / f"{stem}.csv"]:
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
