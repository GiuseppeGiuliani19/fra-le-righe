import numpy as np
import pytest

from irorag import experiments
from irorag.data import Split
from irorag.index import ExampleIndex
from irorag.tasks import IRONY

ALL_SYSTEMS = ("knn", "zero", "random", "rag")
VECTORS = np.array([[1, 0], [0.8, 0.6], [0, 1], [0.6, 0.8]], dtype="float32")


class FakeEmbedder:
    model_name = "finto"

    def __call__(self, texts):
        return VECTORS


class CopyLastExample:
    """LLM finto: ripete l'etichetta dell'ultimo esempio, o dice "ironic" se non ce ne sono."""

    def classify(self, prompts, words):
        rows = []
        for messages in prompts:
            examples = messages[1]["content"].split("Label: ")[1:]
            label = examples[-1].split("\n")[0] if examples else words[1]
            rows.append([float(label == word) for word in words])
        return np.array(rows)


class NeedsTwoExamples:
    def classify(self, prompts, words):
        enough = [m[1]["content"].count("Label: ") >= 2 for m in prompts]
        return np.array([[0.1, 0.9] if ok else [0.9, 0.1] for ok in enough])


@pytest.fixture(autouse=True)
def results_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "RESULTS", tmp_path)
    return tmp_path


@pytest.fixture
def index():
    return ExampleIndex.build(Split(["a", "b", "c", "d"], [0, 0, 1, 1]), FakeEmbedder())


@pytest.fixture
def queries():
    return Split(["primo", "secondo", "terzo", "quarto"], [0, 0, 1, 1])


def test_each_system_sees_the_right_examples(index, queries):
    systems = experiments.run_systems(
        CopyLastExample(), IRONY, index, VECTORS, queries, {"mode": "nearest", "k": 2}, ALL_SYSTEMS
    )
    assert systems["rag"][0].argmax(axis=1).tolist() == [0, 0, 1, 1]
    assert systems["zero"][0].argmax(axis=1).tolist() == [1, 1, 1, 1]
    assert len(systems["random"]) == len(experiments.RANDOM_SEEDS)


def test_explore_passes_the_number_of_examples_it_reports(index, queries, monkeypatch):
    monkeypatch.setattr(experiments, "VARIANTS", (("nearest", 1), ("nearest", 2)))
    experiments.explore(NeedsTwoExamples(), IRONY, index, VECTORS, queries)
    _, runs = experiments.saved(IRONY, "val")
    assert runs["rag_nearest_1"][0][0].tolist() == [0.9, 0.1]
    assert runs["rag_nearest_2"][0][0].tolist() == [0.1, 0.9]


def test_explore_keeps_the_best_variant(index, queries, monkeypatch):
    class GoodOnlyWithTwo(CopyLastExample):
        def classify(self, prompts, words):
            copied = super().classify(prompts, words)
            return copied if prompts[0][1]["content"].count("Label: ") == 2 else copied * 0 + 0.5

    monkeypatch.setattr(experiments, "VARIANTS", (("nearest", 1), ("nearest", 2), ("nearest", 3)))
    best = experiments.explore(GoodOnlyWithTwo(), IRONY, index, VECTORS, queries)
    assert best == {"mode": "nearest", "k": 2}
    _, runs = experiments.saved(IRONY, "val")
    assert (runs["rag"][0] == runs["rag_nearest_2"][0]).all()


def test_choices_come_from_validation_and_are_applied_to_test(queries):
    val = np.array([[0.4, 0.6], [0.35, 0.65], [0.1, 0.9], [0.1, 0.9]])
    test = np.array([[0.38, 0.62], [0.38, 0.62], [0.1, 0.9], [0.1, 0.9]])
    experiments.save(IRONY, "val", queries, {"roberta": [val]})
    experiments.save(IRONY, "test", queries, {"roberta": [test]})
    selection = experiments.choose(IRONY)
    assert 0.65 < selection["thresholds"]["roberta"] <= 0.9
    assert selection["classifier"] == "roberta"
    _, labels = experiments.labels_by_system(IRONY, "test", selection)
    assert labels["roberta"][0].tolist() == [0, 0, 1, 1]


def test_saved_probabilities_keep_differences_close_to_one(queries):
    almost_certain = np.array([[1e-9, 1 - 1e-9], [1e-6, 1 - 1e-6]] * 2)
    experiments.save(IRONY, "val", queries, {"zero": [almost_certain]})
    assert (experiments.saved(IRONY, "val")[1]["zero"][0] == almost_certain).all()


def test_report_covers_systems_saved_at_different_times(index, queries):
    perfect = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]])
    options = {"mode": "nearest", "k": 2}
    llm_runs = experiments.run_systems(
        CopyLastExample(), IRONY, index, VECTORS, queries, options, ALL_SYSTEMS
    )
    for split_name in ("val", "test"):
        trained = {name: [perfect] for name in experiments.CLASSIFIERS}
        experiments.save(IRONY, split_name, queries, trained)
        experiments.save(IRONY, split_name, queries, llm_runs)
    experiments.choose(IRONY)
    text = experiments.write_report().read_text("utf-8")
    for title in experiments.SYSTEMS.values():
        assert f"| {title} |" in text
    assert "| LLM con esempi recuperati (RAG) | 1,000 | 1,000 | 1,000 |" in text
    assert "non distinguibile dal caso" in text


def test_probabilities_from_different_data_are_refused(queries):
    experiments.save(IRONY, "test", queries, {})
    with pytest.raises(ValueError, match="dati diversi"):
        experiments.save(IRONY, "test", Split(["x"], [1]), {})
