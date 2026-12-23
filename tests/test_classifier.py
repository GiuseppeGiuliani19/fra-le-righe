import pytest
import torch
from transformers import BatchEncoding, RobertaConfig, RobertaModel

from irorag import classifier
from irorag.classifier import balance_emotions, preprocess
from irorag.tasks import EMOTION, IRONY


class FakeTokenizer:
    """Un token per lettera."""

    def __len__(self):
        return 60

    def add_special_tokens(self, tokens):
        pass

    def __call__(self, texts, **options):
        rows = [[ord(c) % 50 + 4 for c in text] for text in texts]
        width = max(map(len, rows))
        ids = torch.tensor([row + [1] * (width - len(row)) for row in rows])
        return BatchEncoding({"input_ids": ids, "attention_mask": (ids != 1).long()})


def test_irony_tokens_stay_whole():
    # Nel notebook "Wooo" diventava "Woo <IRONY <ALTERNATE>>".
    assert preprocess(IRONY, "Halfway ... Wooo") == "Halfway ... Woo <IRONY>"
    assert preprocess(IRONY, "GONNA win!!! lol") == "GONNA <ALTERNATE> win! <EMPHASIS> <IRONY> lol"


def test_emotion_preprocessing_matches_the_notebook():
    text = "@user Welcome to #MPSVT! #SoHappy 😂 http://t.co/x"
    assert preprocess(EMOTION, text) == " Welcome to mpsvt! so happy :face_with_tears_of_joy: "


def test_balance_undersamples_anger_only_and_is_repeatable(monkeypatch):
    monkeypatch.setattr("nltk.download", lambda *args, **kwargs: True)
    monkeypatch.setattr("irorag.classifier._with_synonyms", lambda text, rng: text + "*")
    texts = [f"t{i}" for i in range(1100)]
    labels = [0] * 1000 + [2] * 100
    result = balance_emotions(texts, labels, seed=1)
    assert result == balance_emotions(texts, labels, seed=1)
    assert result[1].count(0) == 850
    assert 175 <= result[1].count(2) <= 200


@pytest.mark.parametrize("task", [IRONY, EMOTION])
def test_saved_weights_give_the_same_probabilities(task, tmp_path, monkeypatch):
    # Un RoBERTa minuscolo al posto di quello vero: niente download e niente GPU.
    config = RobertaConfig(
        vocab_size=60,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=140,
    )
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr(
        classifier.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer()
    )
    monkeypatch.setattr(classifier.AutoConfig, "from_pretrained", lambda *a: config)
    monkeypatch.setattr(
        classifier.AutoModel, "from_pretrained", lambda *a, **k: RobertaModel(config)
    )
    trained = classifier.Classifier(task, "roberta")
    trained._save(tmp_path / "pesi.safetensors")
    loaded = classifier.Classifier(task, "roberta", tmp_path / "pesi.safetensors")
    texts = ["hello there", "so good"]
    assert loaded.probabilities(texts) == pytest.approx(trained.probabilities(texts), abs=1e-3)
