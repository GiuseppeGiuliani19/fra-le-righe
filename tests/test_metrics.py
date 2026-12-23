import numpy as np
import pytest
from sklearn.metrics import f1_score

from irorag.metrics import bootstrap_difference, f1_per_class, scores
from irorag.tasks import EMOTION, IRONY


def test_scores_match_a_hand_computed_case():
    result = scores(IRONY, np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]))
    assert result["accuracy"] == 0.75
    assert result["f1_positive"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_macro_f1_counts_classes_that_never_appear():
    result = scores(EMOTION, np.array([0, 1]), np.array([0, 1]))
    assert result["macro_f1"] == 0.5
    assert "f1_positive" not in result


def test_bootstrap_sees_a_real_difference_and_ignores_a_null_one():
    gold = np.array([0, 1] * 100)
    noisy = gold.copy()
    noisy[:80] = 1 - noisy[:80]
    clear = bootstrap_difference(IRONY, gold, [gold], [noisy], n_samples=100)
    assert clear["low"] > 0
    assert clear["low"] <= clear["difference"] <= clear["high"]
    null = bootstrap_difference(IRONY, gold, [noisy], [noisy, noisy], n_samples=100)
    assert null == {"difference": 0, "low": 0, "high": 0}


def test_f1_matches_scikit_learn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        gold, predicted = rng.integers(0, 4, (2, 15))
        expected = f1_score(gold, predicted, labels=range(4), average=None, zero_division=0)
        assert f1_per_class(gold, predicted, 4) == pytest.approx(expected)
