"""Metriche e intervalli di confidenza."""

import numpy as np

from .tasks import Task


def f1_per_class(gold: np.ndarray, predicted: np.ndarray, n_labels: int) -> np.ndarray:
    """F1 di ogni classe; 0 se la classe non compare. Con NumPy, perché il bootstrap la ripete."""
    hits = np.bincount(gold[gold == predicted], minlength=n_labels)
    seen = np.bincount(gold, minlength=n_labels) + np.bincount(predicted, minlength=n_labels)
    return 2 * hits / np.maximum(seen, 1)


def scores(task: Task, gold: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    f1 = f1_per_class(gold, predicted, len(task.labels))
    result = {"macro_f1": float(f1.mean()), "accuracy": float(np.mean(gold == predicted))}
    if task.positive is not None:
        # Metrica ufficiale di TweetEval per l'ironia: F1 della sola classe ironica.
        result["f1_positive"] = float(f1[task.positive])
    return result


def bootstrap_difference(
    task: Task,
    gold: np.ndarray,
    first: list[np.ndarray],
    second: list[np.ndarray],
    n_samples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Differenza di macro F1 (first - second) con intervallo al 95%.

    Ogni sistema è una lista di predizioni, una per ripetizione: gli esempi a caso hanno più
    semi e se ne usa la media. A ogni giro si ricampionano gli stessi tweet per entrambi. Se
    l'intervallo contiene lo zero, con questo test la differenza non si distingue dal caso.
    """
    rng = np.random.default_rng(seed)

    def mean_macro_f1(runs: list[np.ndarray], rows: np.ndarray) -> float:
        return np.mean([f1_per_class(gold[rows], run[rows], len(task.labels)) for run in runs])

    def difference(rows: np.ndarray) -> float:
        return float(mean_macro_f1(first, rows) - mean_macro_f1(second, rows))

    samples = [difference(rng.integers(0, len(gold), len(gold))) for _ in range(n_samples)]
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "difference": difference(np.arange(len(gold))),
        "low": float(low),
        "high": float(high),
    }
