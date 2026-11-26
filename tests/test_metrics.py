import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from promptlab.labels import INVALID, LABELS
from promptlab.metrics import (
    accuracy,
    bootstrap_ci,
    consistency,
    macro_f1,
    paired_bootstrap_diff,
    verdict,
    wilson,
)


def _data(seed=0, n=400):
    rng = np.random.default_rng(seed)
    y = list(rng.choice(LABELS, n))
    p = [t if rng.random() < 0.7 else str(rng.choice(LABELS + [INVALID])) for t in y]
    return y, p


def test_accuracy_and_macro_f1_match_sklearn():
    y, p = _data()
    assert accuracy(y, p) == pytest.approx(accuracy_score(y, p))
    # INVALID is not a class: sklearn gets labels=LABELS so INVALID counts as FN only, as in our definition
    assert macro_f1(y, p) == pytest.approx(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))


def test_invalid_counts_wrong():
    assert accuracy(["a", "b"], [INVALID, "b"]) == 0.5


def test_wilson_known_value():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_bootstrap_is_deterministic_and_brackets_mean():
    v = [1.0] * 70 + [0.0] * 30
    assert bootstrap_ci(v, seed=1) == bootstrap_ci(v, seed=1)
    lo, hi = bootstrap_ci(v)
    assert lo < 0.7 < hi


def test_paired_diff_and_verdict():
    a = [0.0] * 50 + [1.0] * 50
    b = [1.0] * 50 + [1.0] * 50
    d = paired_bootstrap_diff(a, b)
    assert d["diff"] == pytest.approx(0.5) and d["ci_low"] > 0
    assert verdict(d, "increase") == "supported"
    assert verdict(d, "decrease") == "contradicted"
    same = paired_bootstrap_diff(a, a)
    assert verdict(same, "increase") == "inconclusive"


def test_consistency():
    c = consistency([["a", "b", "c"], ["a", "b", "x"], ["a", "y", "c"]])
    assert c["unanimity"] == pytest.approx(1 / 3)
    assert 0 < c["pairwise_agreement"] < 1
    assert np.isnan(consistency([["a"]])["pairwise_agreement"])
