"""Il RAG completo: prepara i file, recupera gli esempi, classifica, spiega."""

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import prompts
from .data import load
from .decision import decide
from .experiments import read_selection, retrieve
from .index import Embedder, Example, ExampleIndex
from .tasks import TASKS, Task

ARTIFACTS = Path("artifacts")
# "utente/nome" su Hugging Face con i pesi già addestrati; None finché non sono pubblicati.
CLASSIFIERS_REPO: str | None = None
DEFAULT_EXAMPLES = {"mode": "nearest", "k": 8}


def index_folder(task: Task) -> Path:
    return ARTIFACTS / "index" / task.name


def classifier_path(task: Task, base: str) -> Path:
    return ARTIFACTS / "classifiers" / f"{task.name}_{base}.safetensors"


def build_index(task: Task, embedder: Embedder) -> dict[str, int]:
    """Scarica i dati dalla fonte e costruisce l'indice. Restituisce la dimensione degli split."""
    splits = load(task)
    ExampleIndex.build(splits["train"], embedder).save(index_folder(task))
    return {name: len(split) for name, split in splits.items()}


def prepare_app() -> None:
    """Procura ciò che manca per usare l'app senza addestrare: indici e classificatori scelti."""
    missing = [task for task in TASKS.values() if not index_folder(task).exists()]
    if missing:
        embedder = Embedder(device="cpu")
        for task in missing:
            build_index(task, embedder)
    for name, chosen in read_selection().items():
        path = classifier_path(TASKS[name], chosen["classifier"])
        if path.exists():
            continue
        if CLASSIFIERS_REPO is None:
            command = f"irorag train --base {chosen['classifier']}"
            raise FileNotFoundError(f"Manca il classificatore {path}: lancia prima `{command}`")
        hf_hub_download(CLASSIFIERS_REPO, path.name, local_dir=path.parent)


@dataclass(frozen=True)
class Analysis:
    label: int
    examples: list[Example]
    explanation: str


class Rag:
    def __init__(self, llm):
        self.llm = llm
        self.indexes = {name: ExampleIndex.load(index_folder(t)) for name, t in TASKS.items()}
        models = {index.embedding_model for index in self.indexes.values()}
        if len(models) != 1:
            raise ValueError("Gli indici usano modelli diversi: rilancia `irorag prepare`")
        self.embedder = Embedder(models.pop(), device="cpu")
        self.selection = read_selection()

    def examples(self, task: Task, tweets: list[str]) -> list[list[Example]]:
        """Gli esempi per ogni tweet, scelti nel modo risultato migliore sulla validazione."""
        chosen = self.selection.get(task.name, {}).get("examples", DEFAULT_EXAMPLES)
        index = self.indexes[task.name]
        return retrieve(index, task, self.embedder(tweets), chosen["mode"], chosen["k"])

    def opinions(self, task: Task, tweets: list[str], examples: list[list[Example]]) -> list[int]:
        """L'etichetta dell'LLM per ogni tweet, con la stessa soglia usata per misurarlo."""
        messages = [
            prompts.classification(task, tweet, chosen)
            for tweet, chosen in zip(tweets, examples, strict=True)
        ]
        threshold = self.selection.get(task.name, {}).get("thresholds", {}).get("rag")
        return decide(self.llm.classify(messages, task.words), threshold).tolist()

    def analyse(self, task: Task, tweet: str, language: str = "Italian") -> Analysis:
        [examples] = self.examples(task, [tweet])
        [label] = self.opinions(task, [tweet], [examples])
        text = self.llm.write(prompts.explanation(task, tweet, label, examples, language))
        return Analysis(label, examples, text)
