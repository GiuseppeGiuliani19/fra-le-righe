"""Dalle probabilità all'etichetta. Tutto ciò che si sceglie qui si sceglie sulla validazione."""

import numpy as np

from .metrics import scores
from .tasks import Task

QUANTILES = np.linspace(0.05, 0.95, 19)
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)


def decide(probabilities: np.ndarray, threshold: float | None) -> np.ndarray:
    """Con due classi usa la soglia sulla seconda, altrimenti prende la più probabile."""
    if threshold is None:
        return probabilities.argmax(axis=1)
    return (probabilities[:, 1] >= threshold).astype(int)


def choose_threshold(task: Task, gold: np.ndarray, probabilities: np.ndarray) -> float | None:
    """Soglia con il macro F1 migliore; a parità, la più vicina a 0,5.

    Serve a confrontare i sistemi ad armi pari: un LLM non calibrato può dire quasi sempre
    "ironico" pur ordinando bene i tweet dal meno al più ironico. Le soglie da provare sono
    quantili delle probabilità e non valori fissi, perché quelle di un LLM stanno quasi tutte
    oltre 0,99: così ogni sistema ha lo stesso numero di soglie, distribuite dove servono.
    """
    if task.positive is None:
        return None
    candidates = np.quantile(probabilities[:, 1], QUANTILES)
    candidates = sorted(candidates, key=lambda threshold: abs(threshold - 0.5))
    return float(
        max(candidates, key=lambda t: scores(task, gold, decide(probabilities, t))["macro_f1"])
    )


def blend(first: np.ndarray, second: np.ndarray, weight: float) -> np.ndarray:
    return weight * first + (1 - weight) * second


def choose_weight(
    task: Task, gold: np.ndarray, first: np.ndarray, second: np.ndarray
) -> tuple[float, float | None]:
    """Peso di `first` nella media con `second`, e soglia da usare con quel peso."""

    def quality(weight: float) -> float:
        mixed = blend(first, second, weight)
        return scores(task, gold, decide(mixed, choose_threshold(task, gold, mixed)))["macro_f1"]

    weight = float(max(WEIGHTS, key=quality))
    return weight, choose_threshold(task, gold, blend(first, second, weight))
