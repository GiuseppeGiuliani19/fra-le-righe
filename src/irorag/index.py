"""Indice FAISS dei tweet etichettati: è la "memoria" da cui il RAG pesca gli esempi."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .data import Split, clean

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class Example:
    text: str
    label: int
    score: float | None = None  # similarità coseno; None se scelto a caso


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def __call__(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            [clean(text) for text in texts], batch_size=64, normalize_embeddings=True
        )
        return np.asarray(vectors, dtype="float32")

    def free(self) -> None:
        """Libera la memoria della GPU; dopo non si può più usare."""
        import torch

        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class ExampleIndex:
    def __init__(self, index: faiss.Index, train: Split, embedding_model: str):
        if index.ntotal != len(train):
            raise ValueError(f"L'indice ha {index.ntotal} vettori ma i tweet sono {len(train)}")
        self.index = index
        self.train = train
        self.embedding_model = embedding_model

    @classmethod
    def build(cls, train: Split, embedder) -> "ExampleIndex":
        vectors = embedder(train.texts)
        # Con vettori normalizzati il prodotto interno è la similarità coseno. Per qualche
        # migliaio di tweet la ricerca esatta è immediata, non serve un indice approssimato.
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, train, embedder.model_name)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        # Scrive Python e non FAISS, che su Windows non apre i percorsi con lettere accentate.
        (folder / "index.faiss").write_bytes(faiss.serialize_index(self.index).tobytes())
        content = {
            "embedding_model": self.embedding_model,
            "texts": self.train.texts,
            "labels": self.train.labels,
        }
        (folder / "examples.json").write_text(json.dumps(content, ensure_ascii=False), "utf-8")

    @classmethod
    def load(cls, folder: Path) -> "ExampleIndex":
        if not (folder / "examples.json").exists():
            raise FileNotFoundError(f"Manca l'indice in {folder}: lancia prima `irorag prepare`")
        raw = np.frombuffer((folder / "index.faiss").read_bytes(), dtype="uint8")
        content = json.loads((folder / "examples.json").read_text("utf-8"))
        train = Split(content["texts"], content["labels"])
        return cls(faiss.deserialize_index(raw), train, content["embedding_model"])

    def similar(self, vectors: np.ndarray, k: int) -> list[list[Example]]:
        """I k tweet più simili a ciascun vettore, dal più al meno simile."""
        scores, ids = self.index.search(vectors, min(k, len(self.train)))
        return [
            [self._example(i, float(s)) for i, s in zip(row_ids, row_scores)]
            for row_ids, row_scores in zip(ids, scores)
        ]

    def balanced(self, vectors: np.ndarray, k: int, n_labels: int) -> list[list[Example]]:
        """Come similar, ma con lo stesso numero di vicini per ogni etichetta.

        Così l'LLM vede sempre i casi più vicini di tutte le classi e non viene trascinato da
        quella più frequente tra i vicini.
        """
        per_label = k // n_labels
        rows = []
        for ranking in self.similar(vectors, len(self.train)):
            chosen = [
                example
                for label in range(n_labels)
                for example in [e for e in ranking if e.label == label][:per_label]
            ]
            rows.append(sorted(chosen, key=lambda example: -example.score))
        return rows

    def random(self, n_queries: int, k: int, seed: int) -> list[list[Example]]:
        """k tweet a caso per ogni domanda: serve a capire se conta davvero la somiglianza."""
        rng = random.Random(seed)
        return [
            [self._example(i) for i in rng.sample(range(len(self.train)), k)]
            for _ in range(n_queries)
        ]

    def _example(self, i: int, score: float | None = None) -> Example:
        return Example(self.train.texts[i], self.train.labels[i], score)


def vote(neighbours: list[Example], n_labels: int) -> np.ndarray:
    """kNN: quota di somiglianza che va a ogni etichetta, senza usare l'LLM."""
    totals = np.zeros(n_labels)
    for example in neighbours:
        totals[example.label] += example.score
    return totals / totals.sum()
