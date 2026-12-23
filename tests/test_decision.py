import numpy as np
import pytest

from irorag.decision import blend, choose_threshold, choose_weight, decide
from irorag.tasks import EMOTION, IRONY


def ironic(*values):
    values = np.array(values)
    return np.stack([1 - values, values], axis=1)


def test_threshold_fixes_a_model_that_always_says_ironic():
    gold = np.array([0, 0, 1, 1])
    probabilities = ironic(0.6, 0.7, 0.86, 0.9)
    threshold = choose_threshold(IRONY, gold, probabilities)
    assert 0.7 < threshold <= 0.86
    assert decide(probabilities, threshold).tolist() == [0, 0, 1, 1]


def test_threshold_follows_a_model_that_is_always_almost_certain():
    # Un LLM può dare 0,999 a tutto e ordinare bene lo stesso: la soglia deve arrivare fin lì.
    gold = np.array([0, 0, 1, 1])
    probabilities = ironic(1 - 1e-4, 1 - 1e-5, 1 - 1e-8, 1 - 1e-9)
    threshold = choose_threshold(IRONY, gold, probabilities)
    assert decide(probabilities, threshold).tolist() == [0, 0, 1, 1]


def test_threshold_stays_near_half_when_it_does_not_matter():
    threshold = choose_threshold(IRONY, np.array([0, 1]), ironic(0.1, 0.9))
    assert threshold == pytest.approx(0.5)


def test_more_than_two_classes_use_the_most_likely():
    probabilities = np.array([[0.1, 0.2, 0.6, 0.1]])
    assert choose_threshold(EMOTION, np.array([2]), probabilities) is None
    assert decide(probabilities, None).tolist() == [2]


def test_weight_ignores_a_useless_partner():
    gold = np.array([0, 1] * 20)
    good, useless = ironic(*(gold * 0.8 + 0.1)), ironic(*(0.9 - gold * 0.8))
    weight, threshold = choose_weight(IRONY, gold, good, useless)
    mixed = blend(good, useless, weight)
    assert weight > 0.5
    assert (decide(mixed, threshold) == gold).all()


def test_blend_is_a_weighted_mean():
    assert blend(ironic(1.0), ironic(0.0), 0.3)[0, 1] == pytest.approx(0.3)
