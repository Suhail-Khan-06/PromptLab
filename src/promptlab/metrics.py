"""Metric definitions (formulas documented in docs/METRICS.md).

All functions are pure and take plain lists, so they are unit-tested against scikit-learn where one exists.
INVALID / BLOCKED predictions never equal any gold label, so they are counted wrong (and never as a false
positive for some other class).
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from .labels import LABELS


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else float("nan")


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str] | None = None) -> float:
    """Unweighted mean of per-label F1 over `labels` (default: all 21 labels, incl. `other`).
    A label with no gold items and no predictions contributes F1 = 0 only if it is in `labels`
    (here every label has gold items by construction)."""
    labels = labels or LABELS
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, a.size, size=(n_boot, a.size))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean(b - a) over the SAME items with a percentile bootstrap CI. Items, not calls, are resampled."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    lo, hi = bootstrap_ci(list(d), n_boot, seed)
    return {"diff": float(d.mean()) if d.size else float("nan"), "ci_low": lo, "ci_high": hi, "n": int(d.size)}


def verdict(diff: dict, expected: str) -> str:
    """expected: 'increase' | 'decrease' | 'change'. supported / contradicted / inconclusive from the 95% CI."""
    lo, hi = diff["ci_low"], diff["ci_high"]
    if math.isnan(lo):
        return "inconclusive"
    if lo > 0:
        return "supported" if expected in ("increase", "change") else "contradicted"
    if hi < 0:
        return "supported" if expected in ("decrease", "change") else "contradicted"
    return "inconclusive"


def consistency(preds_by_seed: list[list[str]]) -> dict:
    """preds_by_seed[s][i] = prediction of run s on item i (same items, different seeds).
    pairwise_agreement: mean over items of the fraction of seed pairs that agree.
    unanimity: share of items where every seed gives the same answer."""
    runs = len(preds_by_seed)
    if runs < 2:
        return {"pairwise_agreement": float("nan"), "unanimity": float("nan"), "runs": runs}
    n = len(preds_by_seed[0])
    pair = [np.mean([preds_by_seed[a][i] == preds_by_seed[b][i] for a, b in combinations(range(runs), 2)]) for i in range(n)]
    una = [len({preds_by_seed[s][i] for s in range(runs)}) == 1 for i in range(n)]
    return {"pairwise_agreement": float(np.mean(pair)), "unanimity": float(np.mean(una)), "runs": runs}


def percentile(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")
