"""Scarica TweetEval e prepara gli split, togliendo ciò che falserebbe la valutazione."""

import html
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .tasks import Task

# Commit fissato: gli stessi dati per chiunque rilanci il progetto.
TWEETEVAL_COMMIT = "3eb5e91dd5070b5a5931df4e70cbab5978e3c50c"
BASE_URL = f"https://raw.githubusercontent.com/cardiffnlp/tweeteval/{TWEETEVAL_COMMIT}/datasets"
SPLITS = ("train", "val", "test")

# In train e val questi hashtag sono già stati tolti da chi ha creato il dataset; nel test di
# TweetEval no, e ce l'hanno tutti i tweet ironici. Lasciarli vuol dire regalare la risposta.
GIVEAWAY_HASHTAGS = re.compile(r"#(?:irony|sarcasm|not)\b", re.IGNORECASE)

# Alcune righe di train hanno inglobato altri tweet con id ed etichetta: "3030<TAB>0<TAB>...".
MERGED_ROWS = re.compile(r"\d+\t[01]\t")


@dataclass(frozen=True)
class Split:
    texts: list[str]
    labels: list[int]

    def __post_init__(self):
        if len(self.texts) != len(self.labels):
            raise ValueError(f"{len(self.texts)} testi ma {len(self.labels)} etichette")

    def __len__(self):
        return len(self.texts)


def download(task: Task, data_dir: Path) -> None:
    folder = data_dir / task.name
    folder.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for kind in ("text", "labels"):
            target = folder / f"{split}_{kind}.txt"
            if target.exists():
                continue
            with urllib.request.urlopen(
                f"{BASE_URL}/{task.name}/{target.name}", timeout=60
            ) as response:
                content = response.read()
            target.write_bytes(content)


def read_split(task: Task, split: str, data_dir: Path) -> Split:
    folder = data_dir / task.name
    labels = [int(x) for x in (folder / f"{split}_labels.txt").read_text("utf-8").split()]
    # Non splitlines(): spezzerebbe anche sui separatori Unicode dentro i tweet.
    lines = (folder / f"{split}_text.txt").read_text("utf-8").split("\n")
    if lines and not lines[-1]:
        lines.pop()
    return Split(lines, labels)


def clean(text: str) -> str:
    """Pulizia leggera per embedding e LLM: emoji e hashtag restano, sono indizi utili."""
    text = html.unescape(text)
    text = re.sub(r"http\S+|www\.\S+|@\w+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def remove_giveaways(text: str) -> str:
    return re.sub(r"[ \t]+", " ", GIVEAWAY_HASHTAGS.sub(" ", text)).strip()


def fingerprint(text: str) -> str:
    """Chiave per riconoscere lo stesso tweet a meno di menzioni, link e punteggiatura."""
    return " ".join(re.findall(r"\w+", clean(text).lower()))


def prepare_train(train: Split, held_out: list[Split]) -> Split:
    """Toglie righe corrotte, doppioni e tweet presenti anche in validazione o test."""
    seen = {fingerprint(text) for split in held_out for text in split.texts}
    texts, labels = [], []
    for text, label in zip(train.texts, train.labels):
        key = fingerprint(text)
        # Un tweet di sole menzioni o emoji ha chiave vuota: non è un doppione degli altri.
        if MERGED_ROWS.search(text) or (key and key in seen):
            continue
        seen.add(key)
        texts.append(text)
        labels.append(label)
    return Split(texts, labels)


def load(task: Task, data_dir: Path = Path("data")) -> dict[str, Split]:
    """Restituisce train, val, test e, per l'ironia, test_raw con gli hashtag originali."""
    download(task, data_dir)
    splits = {name: read_split(task, name, data_dir) for name in SPLITS}
    if task.name == "irony":
        raw = splits["test"]
        splits["test_raw"] = raw
        splits["test"] = Split([remove_giveaways(text) for text in raw.texts], raw.labels)
    # Dopo aver tolto gli hashtag dal test, altrimenti "x" e "x #irony" sembrano tweet diversi.
    held_out = [split for name, split in splits.items() if name != "train"]
    splits["train"] = prepare_train(splits["train"], held_out)
    return splits
