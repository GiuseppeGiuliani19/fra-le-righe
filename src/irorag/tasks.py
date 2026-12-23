"""I due compiti: etichette del dataset e parole con cui risponde l'LLM."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    labels: tuple[str, ...]  # nell'ordine degli id del dataset
    words: tuple[str, ...]  # come l'LLM scrive ogni etichetta
    instruction: str
    positive: int | None = None  # classe usata dalla metrica ufficiale, se è una sola


IRONY = Task(
    name="irony",
    labels=("non_irony", "irony"),
    words=("not ironic", "ironic"),
    instruction=(
        "Decide whether a tweet is ironic. A tweet is ironic when the author means something "
        "different from, or opposite to, what the words literally say (sarcasm included)."
    ),
    positive=1,
)

EMOTION = Task(
    name="emotion",
    labels=("anger", "joy", "optimism", "sadness"),
    words=("anger", "joy", "optimism", "sadness"),
    instruction="Decide which emotion the author of a tweet mainly expresses.",
)

TASKS = {task.name: task for task in (IRONY, EMOTION)}
