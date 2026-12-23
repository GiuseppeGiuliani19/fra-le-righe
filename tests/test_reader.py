import numpy as np
import pytest

from irorag import reader
from irorag.index import Example
from irorag.pipeline import Rag
from irorag.tasks import EMOTION, IRONY
from irorag.triage import MISLEADING, NEGATIVE, UNCLEAR

SELECTION = {
    "irony": {"classifier": "twitter", "thresholds": {"twitter": 0.7, "roberta": 0.1, "rag": 0.99}},
    "emotion": {"classifier": "roberta", "thresholds": {"roberta": None, "rag": None}},
}


class FakeClassifier:
    def __init__(self, task, base, weights, device):
        assert device == "cpu"  # l'LLM finto è a 4 bit, cioè la GPU è piccola
        assert base == SELECTION[task.name]["classifier"]
        assert weights.name.startswith(f"{task.name}_{base}")
        self.task = task

    def probabilities(self, texts):
        if self.task is IRONY:
            return np.array([[0.2, 0.8] if "ironic" in t else [0.4, 0.6] for t in texts])
        return np.array([[0.9, 0.1, 0, 0] if "bad" in t else [0.1, 0.9, 0, 0] for t in texts])


class FakeLLM:
    """Sull'ironia dice sempre "ironic", con la convinzione scelta; sulle emozioni "anger"."""

    irony = 0.995
    asked = 0
    four_bit = True

    def classify(self, prompts, words):
        self.asked += len(prompts)
        if words == IRONY.words:
            return np.array([[1 - self.irony, self.irony]] * len(prompts))
        return np.eye(len(words))[[0] * len(prompts)]

    def write(self, messages):
        return messages[1]["content"]


class FakeRag(Rag):
    def __init__(self, llm):
        self.llm, self.selection = llm, SELECTION

    def examples(self, task, tweets):
        return [[Example("simile", 0, 0.9)] for _ in tweets]


@pytest.fixture
def comment_reader(monkeypatch):
    monkeypatch.setattr(reader, "Classifier", FakeClassifier)
    monkeypatch.setattr(reader, "Rag", FakeRag)
    return reader.CommentReader(FakeLLM())


def test_irony_uses_the_threshold_of_the_chosen_classifier(comment_reader):
    # 0,6 supera la soglia di "roberta" ma non quella di "twitter", che è il modello scelto.
    readings = {r.text: r.signal for r in comment_reader.read(["ironic", "plain", "bad"])}
    assert readings["ironic"] == MISLEADING
    assert readings["plain"] != MISLEADING
    assert readings["bad"] == NEGATIVE


def test_explanation_covers_what_matters_for_each_comment(comment_reader):
    misleading, negative = comment_reader.read(["ironic", "bad"])
    why = comment_reader.explain(misleading)
    assert (why.task, why.label, why.agrees) == (IRONY, 1, True)
    assert "Assigned label: ironic" in why.text
    why = comment_reader.explain(negative)
    assert (why.task, why.label, why.agrees) == (EMOTION, 0, True)


def test_irony_is_reported_only_if_the_rag_confirms_it_with_its_own_threshold(comment_reader):
    comment_reader.rag.llm.irony = 0.98  # sotto la soglia del RAG, che è 0,99
    [doubtful] = comment_reader.read(["ironic"])
    assert doubtful.signal == UNCLEAR
    why = comment_reader.explain(doubtful)
    assert (why.task, why.label, why.agrees) == (IRONY, 1, False)


def test_the_llm_reads_only_suspicious_comments(comment_reader):
    comment_reader.read(["ironic", "plain", "bad", "another ironic"])
    assert comment_reader.rag.llm.asked == 2
