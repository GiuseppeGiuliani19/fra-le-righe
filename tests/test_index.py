import numpy as np
import pytest

from irorag.data import Split
from irorag.index import Example, ExampleIndex, vote

VECTORS = {"nord": [0, 1], "nord-est": [0.6, 0.8], "est": [1, 0], "ovest": [-1, 0]}


class FakeEmbedder:
    """Vettori scelti a mano, così il vicino giusto si conosce in anticipo."""

    model_name = "finto"

    def __call__(self, texts):
        return np.array([VECTORS[text] for text in texts], dtype="float32")


@pytest.fixture
def index():
    train = Split(["nord-est", "est", "ovest"], [1, 0, 0])
    return ExampleIndex.build(train, FakeEmbedder())


def test_similar_returns_nearest_first(index):
    found = index.similar(FakeEmbedder()(["nord"]), k=2)[0]
    assert found[0].text == "nord-est"
    assert found[0].score == pytest.approx(0.8)
    assert found[0].score >= found[1].score


def test_k_larger_than_the_index_is_capped(index):
    assert len(index.similar(FakeEmbedder()(["nord"]), k=10)[0]) == 3


def test_save_and_load_keep_the_results(index, tmp_path):
    folder = tmp_path / "caffè"
    index.save(folder)
    loaded = ExampleIndex.load(folder)
    query = FakeEmbedder()(["nord"])
    assert loaded.similar(query, 3) == index.similar(query, 3)
    assert loaded.embedding_model == "finto"


def test_random_examples_depend_only_on_the_seed(index):
    assert index.random(5, 2, seed=1) == index.random(5, 2, seed=1)
    assert index.random(20, 2, seed=1) != index.random(20, 2, seed=2)
    assert all(row[0] != row[1] for row in index.random(20, 2, seed=1))


def test_vote_weighs_by_similarity():
    neighbours = [Example("a", 1, 0.9), Example("b", 0, 0.3), Example("c", 0, 0.3)]
    assert vote(neighbours, 2) == pytest.approx([0.4, 0.6])


def test_balanced_takes_the_nearest_of_each_label(index):
    found = index.balanced(FakeEmbedder()(["est"]), k=2, n_labels=2)[0]
    assert [(e.text, e.label) for e in found] == [("est", 0), ("nord-est", 1)]
