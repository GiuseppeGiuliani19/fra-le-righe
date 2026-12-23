import numpy as np

from irorag.triage import MISLEADING, NEGATIVE, POSITIVE, UNCLEAR, read, signal, suspicious

ANGER, JOY = np.array([0.9, 0.05, 0.03, 0.02]), np.array([0.05, 0.9, 0.03, 0.02])
FLAT = np.array([0.3, 0.3, 0.2, 0.2])


def test_signal_for_each_case():
    assert signal(JOY, irony_confirmed=True) == MISLEADING
    assert signal(JOY, irony_confirmed=False) == UNCLEAR  # i due modelli non sono d'accordo
    assert signal(JOY, irony_confirmed=None) == POSITIVE
    assert signal(ANGER, irony_confirmed=None) == NEGATIVE
    assert signal(FLAT, irony_confirmed=None) == UNCLEAR


def test_only_positive_comments_can_be_misleading():
    emotions = np.stack([JOY, JOY, ANGER])
    assert suspicious(emotions, np.array([0.5, 0.4, 0.9]), 0.5).tolist() == [True, False, False]


def test_read_puts_urgent_comments_first():
    readings = read(
        ["bene", "ironico poco", "ironico molto", "male"],
        np.stack([JOY, JOY, JOY, ANGER]),
        np.array([0.1, 0.6, 0.9, 0.2]),
        [None, True, True, None],
    )
    assert [r.text for r in readings] == ["ironico molto", "ironico poco", "male", "bene"]
