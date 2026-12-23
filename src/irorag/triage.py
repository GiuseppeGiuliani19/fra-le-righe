"""L'uso reale: leggere i commenti dei clienti senza farsi ingannare dall'ironia.

"Fantastico, terzo ritardo della settimana" per un classificatore di emozioni è gioia. Mettendo
insieme i due modelli, un commento positivo solo in apparenza viene segnalato.
"""

from dataclasses import dataclass

import numpy as np

from .tasks import EMOTION

MISLEADING = "Tono ingannevole"
NEGATIVE = "Negativo"
UNCLEAR = "Da rileggere"
POSITIVE = "Positivo"
SIGNALS = (MISLEADING, NEGATIVE, UNCLEAR, POSITIVE)  # nell'ordine in cui conviene leggerli

POSITIVE_EMOTIONS = {EMOTION.labels.index("joy"), EMOTION.labels.index("optimism")}
MIN_CONFIDENCE = 0.6


@dataclass(frozen=True)
class Reading:
    text: str
    emotion: int
    emotion_probability: float
    irony_probability: float
    irony_confirmed: bool | None  # None se il classificatore non ha sospettato ironia
    signal: str


def suspicious(emotions: np.ndarray, ironies: np.ndarray, irony_threshold: float) -> np.ndarray:
    """I commenti che sembrano positivi ma per il classificatore sono ironici."""
    positive = np.isin(emotions.argmax(axis=1), list(POSITIVE_EMOTIONS))
    return positive & (ironies >= irony_threshold)


def signal(emotion_probabilities: np.ndarray, irony_confirmed: bool | None) -> str:
    """Il classificatore scambia per ironia anche i ringraziamenti entusiasti: da solo non basta."""
    if irony_confirmed is not None:
        return MISLEADING if irony_confirmed else UNCLEAR
    # Il modello non ha una classe "neutro": se nessuna emozione prevale meglio non fidarsi.
    if emotion_probabilities.max() < MIN_CONFIDENCE:
        return UNCLEAR
    positive = int(emotion_probabilities.argmax()) in POSITIVE_EMOTIONS
    return POSITIVE if positive else NEGATIVE


def read(
    texts: list[str],
    emotions: np.ndarray,
    ironies: np.ndarray,
    irony_confirmed: list[bool | None],
) -> list[Reading]:
    """Un giudizio per commento, dal più al meno urgente; a pari segnale prima i più ironici."""
    readings = [
        Reading(
            text=text,
            emotion=int(emotion.argmax()),
            emotion_probability=float(emotion.max()),
            irony_probability=float(irony),
            irony_confirmed=confirmed,
            signal=signal(emotion, confirmed),
        )
        for text, emotion, irony, confirmed in zip(
            texts, emotions, ironies, irony_confirmed, strict=True
        )
    ]
    return sorted(readings, key=lambda r: (SIGNALS.index(r.signal), -r.irony_probability))
