"""Paired cluster bootstrap for macro F1 differences.

Rows (test beliefs) are grouped into clusters (users). Each bootstrap draw
resamples clusters with replacement and keeps all of a cluster's rows, which
respects the dependence between beliefs from the same user. Both methods are
scored on the same draw, so the difference is paired.

A "method" is a matrix of predictions with one column per model. Its score is
the mean macro F1 across columns, so a single-column method is scored as one
model (e.g. the ensemble or the baseline) and a nine-column method gives the
mean-of-models score used in the paper.

Predictions are coded 1.0 (agree), 0.0 (disagree) or NaN (invalid output).
Invalid outputs count as errors, as in libs.evaluation_metrics.adjusted_macro_f1.
"""
import numpy as np

from libs.evaluation_metrics import adjusted_macro_f1

# Order of the last axis of every count array.
TP, FN, FP, TN, FP_I, FN_I = range(6)


def confusion_indicators(is_agree: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """Per-row confusion indicators, shape (n_rows, n_models, 6).

    is_agree: bool array (n_rows,), the true label.
    preds: float array (n_rows,) or (n_rows, n_models) of 1.0 / 0.0 / NaN.
    """
    preds = np.asarray(preds, dtype=float)
    if preds.ndim == 1:
        preds = preds[:, None]
    agree = np.asarray(is_agree, dtype=bool)[:, None]
    disagree = ~agree
    pred_true = preds == 1.0
    pred_false = preds == 0.0
    invalid = np.isnan(preds)
    return np.stack(
        [
            agree & pred_true,     # TP
            agree & pred_false,    # FN
            disagree & pred_true,  # FP
            disagree & pred_false, # TN
            disagree & invalid,    # FP_i
            agree & invalid,       # FN_i
        ],
        axis=-1,
    ).astype(np.int32)


def cluster_counts(indicators: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Sum row indicators within clusters, shape (n_clusters, n_models, 6)."""
    _, codes = np.unique(clusters, return_inverse=True)
    out = np.zeros((codes.max() + 1,) + indicators.shape[1:], dtype=np.int64)
    np.add.at(out, codes, indicators)
    return out


def macro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """Adjusted macro F1 over the last axis (6 counts); works on any leading shape."""
    c = counts.astype(float)
    return adjusted_macro_f1(
        c[..., TP], c[..., FN], c[..., FP], c[..., TN], c[..., FP_I], c[..., FN_I]
    )


def method_score(counts: np.ndarray) -> np.ndarray:
    """Mean macro F1 across models; counts shape (..., n_models, 6)."""
    return macro_f1_from_counts(counts).mean(axis=-1)


def accuracy_from_counts(counts: np.ndarray) -> np.ndarray:
    """Adjusted accuracy over the last axis (invalid outputs count as errors)."""
    c = counts.astype(float)
    correct = c[..., TP] + c[..., TN]
    return correct / (c.sum(axis=-1) + 1e-7)


METRICS = {"macro_f1": macro_f1_from_counts, "accuracy": accuracy_from_counts}


def cluster_bootstrap(is_agree, clusters, preds, metric: str = "macro_f1",
                      n_boot: int = 10_000, seed: int = 42, chunk: int = 500) -> dict:
    """Observed score and bootstrap SD for one method, resampling clusters.

    The score is the metric averaged across model columns, as in method_score.
    """
    fn = METRICS[metric]
    counts = cluster_counts(confusion_indicators(is_agree, preds), clusters)
    n_clusters = counts.shape[0]
    observed = float(fn(counts.sum(axis=0)).mean(axis=-1))

    rng = np.random.default_rng(seed)
    probs = np.full(n_clusters, 1.0 / n_clusters)
    flat = counts.reshape(n_clusters, -1)
    scores = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        weights = rng.multinomial(n_clusters, probs, size=size)
        boot = (weights @ flat).reshape((size,) + counts.shape[1:])
        scores[start:start + size] = fn(boot).mean(axis=-1)
    return {"score": observed, "sd": float(scores.std(ddof=1)), "n_clusters": int(n_clusters)}


def observed_score(is_agree, preds) -> float:
    """Mean macro F1 across model columns on the full sample (no resampling)."""
    counts = confusion_indicators(is_agree, preds).sum(axis=0)
    return float(method_score(counts))


def paired_cluster_bootstrap(
    is_agree,
    clusters,
    preds_a,
    preds_b,
    n_boot: int = 10_000,
    seed: int = 42,
    ci: float = 95.0,
    chunk: int = 500,
) -> dict:
    """Bootstrap the difference score(A) - score(B).

    Returns observed scores (full sample), the observed difference, the
    percentile CI of the difference, a two-sided bootstrap p-value, and the
    bootstrap distribution of the difference.
    """
    ind_a = confusion_indicators(is_agree, preds_a)
    ind_b = confusion_indicators(is_agree, preds_b)
    ca = cluster_counts(ind_a, clusters)
    cb = cluster_counts(ind_b, clusters)
    n_clusters = ca.shape[0]

    score_a = float(method_score(ca.sum(axis=0)))
    score_b = float(method_score(cb.sum(axis=0)))

    rng = np.random.default_rng(seed)
    probs = np.full(n_clusters, 1.0 / n_clusters)
    flat_a = ca.reshape(n_clusters, -1)
    flat_b = cb.reshape(n_clusters, -1)
    diffs = np.empty(n_boot)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        weights = rng.multinomial(n_clusters, probs, size=size)  # (size, n_clusters)
        boot_a = (weights @ flat_a).reshape((size,) + ca.shape[1:])
        boot_b = (weights @ flat_b).reshape((size,) + cb.shape[1:])
        diffs[start:start + size] = method_score(boot_a) - method_score(boot_b)

    alpha = (100.0 - ci) / 2.0
    low, high = np.percentile(diffs, [alpha, 100.0 - alpha])
    p = min(1.0, 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "score_a": score_a,
        "score_b": score_b,
        "diff": score_a - score_b,
        "ci_low": float(low),
        "ci_high": float(high),
        "p": float(p),
        "n_clusters": int(n_clusters),
        "boot_diffs": diffs,
    }


def holm_adjust(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted
