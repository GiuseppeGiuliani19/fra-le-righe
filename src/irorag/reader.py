"""Il motore dell'app: legge molti commenti insieme e, su richiesta, ne spiega uno.

I classificatori leggono tutto. Sui soli commenti positivi che sembrano ironici interviene l'LLM
con gli esempi recuperati: l'avviso scatta se conferma.
"""

from dataclasses import dataclass

import numpy as np

from . import prompts
from .classifier import Classifier
from .index import Example
from .pipeline import Rag, classifier_path
from .tasks import EMOTION, IRONY, TASKS, Task
from .triage import Reading, read, suspicious


@dataclass(frozen=True)
class Explanation:
    task: Task
    label: int
    probability: float
    agrees: bool  # l'LLM, visti gli esempi, dà la stessa etichetta del classificatore?
    text: str
    examples: list[Example]


class CommentReader:
    def __init__(self, llm):
        self.rag = Rag(llm)
        self.selection = self.rag.selection
        # In 4 GB di memoria video l'LLM ci sta solo da solo: i classificatori vanno sul processore.
        device = "cpu" if llm.four_bit else None
        self.classifiers = {}
        for name, task in TASKS.items():
            base = self.selection[name]["classifier"]
            self.classifiers[name] = Classifier(task, base, classifier_path(task, base), device)

    def _threshold(self, task: Task) -> float | None:
        name = self.selection[task.name]["classifier"]
        return self.selection[task.name]["thresholds"][name]

    def read(self, comments: list[str]) -> list[Reading]:
        emotions = self.classifiers["emotion"].probabilities(comments)
        ironies = self.classifiers["irony"].probabilities(comments)[:, 1]
        confirmed: list[bool | None] = [None] * len(comments)
        rows = np.flatnonzero(suspicious(emotions, ironies, self._threshold(IRONY))).tolist()
        if rows:
            texts = [comments[row] for row in rows]
            opinions = self.rag.opinions(IRONY, texts, self.rag.examples(IRONY, texts))
            for row, opinion in zip(rows, opinions, strict=True):
                confirmed[row] = opinion == IRONY.positive
        return read(comments, emotions, ironies, confirmed)

    def explain(self, reading: Reading) -> Explanation:
        """Spiega ciò che conta per quel commento: l'ironia se è sospetta, altrimenti l'emozione."""
        suspected = reading.irony_confirmed is not None
        task = IRONY if suspected else EMOTION
        label = IRONY.positive if suspected else reading.emotion
        probability = reading.irony_probability if suspected else reading.emotion_probability
        [examples] = self.rag.examples(task, [reading.text])
        messages = prompts.explanation(task, reading.text, label, examples)
        return Explanation(
            task=task,
            label=label,
            probability=probability,
            agrees=self.rag.opinions(task, [reading.text], [examples]) == [label],
            text=self.rag.llm.write(messages),
            examples=examples,
        )
