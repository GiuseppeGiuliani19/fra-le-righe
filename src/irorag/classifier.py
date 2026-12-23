"""I classificatori addestrati: quelli dei notebook della magistrale e varianti più forti.

Cambia solo il modello di partenza:
- "roberta" è quello scritto nei notebook;
- "deberta" è quello che ha prodotto il risultato salvato nel notebook dell'ironia: gli id dei
  token arrivano a 96974, oltre il vocabolario di RoBERTa, e sono quelli di DeBERTa-v3;
- "twitter" è un RoBERTa pre-addestrato su 154 milioni di tweet.

Architettura, preprocessing e iperparametri sono quelli di Irony_Code.ipynb ed
Emotion_Code.ipynb. Cambia solo questo:
- seme fissato, padding dinamico e precisione mista, per ripetibilità e velocità;
- <ALTERNATE> si cerca prima di inserire <IRONY>: nel notebook la regola delle maiuscole
  scattava anche dentro al token appena inserito e lo rompeva ("<IRONY <ALTERNATE>>").
"""

import random
import re
from dataclasses import dataclass
from pathlib import Path

import emoji
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .data import Split
from .metrics import scores
from .tasks import Task

BASE_MODELS = {
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
    "twitter": "cardiffnlp/twitter-roberta-base-2022-154m",
}
SPECIAL_TOKENS = [
    "<ALTERNATE>", "<EXAGGERATION>", "<ELLIPSIS>", "<NUMBER>", "<EMOJI>", "<IRONY>", "<EMPHASIS>",
]  # fmt: skip
SLANG = {
    "lol": "<IRONY> lol",
    "omg": "<EMPHASIS> omg",
    "wtf": "<EMPHASIS> wtf",
    "ikr": "<IRONY> ikr",
    "lmao": "<IRONY> lmao",
    "rofl": "<IRONY> rofl",
}


@dataclass(frozen=True)
class Settings:
    batch_size: int
    learning_rate: float = 2e-5
    weight_decay: float = 0.03
    epochs: int = 12
    patience: int = 4
    min_delta: float = 0.002
    max_length: int = 128


SETTINGS = {"irony": Settings(batch_size=16), "emotion": Settings(batch_size=32)}
IRONY_THRESHOLD = 0.4


# --- Preprocessing -------------------------------------------------------------------------


def _split_hashtag(match: re.Match) -> str:
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+", match.group(0)[1:])
    return " ".join(words).lower()


def preprocess(task: Task, text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = emoji.demojize(text)
    text = re.sub(r"#\w+", _split_hashtag, text)
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    if task.name != "irony":
        return text
    text = re.sub(r"\b[A-Z][a-z]*[A-Z][a-z]*\w*\b", lambda m: f"{m.group(0)} <ALTERNATE>", text)
    text = re.sub(r"(\w)\1{2,}", r"\1\1 <IRONY>", text)
    text = re.sub(r"(!|\?){2,}", r"\1 <EMPHASIS>", text)
    return " ".join(SLANG.get(word.lower(), word) for word in text.split())


def _with_synonyms(text: str, rng: random.Random, probability: float = 0.3) -> str:
    from nltk.corpus import wordnet

    words = []
    for word in text.split():
        synonyms = wordnet.synsets(word) if rng.random() < probability else []
        words.append(synonyms[0].lemmas()[0].name().replace("_", " ") if synonyms else word)
    return " ".join(words)


def balance_emotions(texts: list[str], labels: list[int], seed: int) -> tuple[list, list]:
    """Come nel notebook: 850 tweet di rabbia e quasi il doppio di quelli di ottimismo."""
    import nltk

    nltk.download("wordnet", quiet=True)
    rng = random.Random(seed)
    rows = list(zip(texts, labels))
    anger = [row for row in rows if row[1] == 0]
    others = [row for row in rows if row[1] != 0]
    extra = [(_with_synonyms(t, rng), y) for t, y in rows if y == 2 and rng.random() < 0.9]
    balanced = others + rng.sample(anger, min(850, len(anger))) + extra
    rng.shuffle(balanced)
    return [t for t, _ in balanced], [y for _, y in balanced]


# --- Modelli -------------------------------------------------------------------------------


class IronyClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, dropout: float = 0.3):
        super().__init__()
        self.model = encoder
        size = self.model.config.hidden_size
        self.adaptation = nn.Linear(size, size)
        self.norm = nn.LayerNorm(size)
        self.classifier = nn.Sequential(
            nn.Linear(size, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout),
            nn.LeakyReLU(0.01),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, input_ids, attention_mask):
        first = self.model(input_ids, attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(self.norm(self.adaptation(first)))


class EmotionClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, dropout: float = 0.4):
        super().__init__()
        self.model = encoder
        self.linear = nn.Linear(self.model.config.hidden_size, 256)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, 4)

    def forward(self, input_ids, attention_mask):
        first = self.model(input_ids, attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(self.activation(self.linear(first))))


class Classifier:
    def __init__(
        self, task: Task, base: str, weights: Path | None = None, device: str | None = None
    ):
        """Con weights carica un classificatore già addestrato, altrimenti parte da quello base."""
        self.task = task
        self.base = base
        self.settings = SETTINGS[task.name]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODELS[base], add_prefix_space=True)
        if weights is None:
            # float32 esplicito: DeBERTa è salvato a 16 bit e così non si può addestrare.
            encoder = AutoModel.from_pretrained(BASE_MODELS[base], dtype=torch.float32)
        else:
            encoder = AutoModel.from_config(AutoConfig.from_pretrained(BASE_MODELS[base]))
        if task.name == "irony":
            self.tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
            encoder.resize_token_embeddings(len(self.tokenizer))
            model = IronyClassifier(encoder)
        else:
            model = EmotionClassifier(encoder)
        self.model = model
        if weights is not None:
            self._load(weights)
        self.model.to(self.device)

    def _loss(self, outputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.task.name == "irony":
            return nn.functional.binary_cross_entropy_with_logits(outputs.view(-1), labels.float())
        return nn.functional.cross_entropy(outputs, labels)

    def _decide(self, outputs: torch.Tensor) -> torch.Tensor:
        if self.task.name == "irony":
            return (outputs.view(-1).sigmoid() > IRONY_THRESHOLD).long()
        return outputs.argmax(dim=1)

    def _optimizer(self) -> torch.optim.Optimizer:
        kind = torch.optim.AdamW
        if self.base == "deberta":
            # Il suo vocabolario è enorme: in 4 GB ci sta solo tenendo gli stati di Adam a 8 bit.
            from bitsandbytes.optim import AdamW8bit as kind
        return kind(
            self.model.parameters(),
            lr=self.settings.learning_rate,
            weight_decay=self.settings.weight_decay,
        )

    def _forward(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.settings.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda"):
            outputs = self.model(batch["input_ids"], batch["attention_mask"])
        return outputs.float()

    @torch.no_grad()
    def _run(self, texts: list[str]) -> torch.Tensor:
        """Uscite grezze del modello per testi già preprocessati."""
        self.model.eval()
        size = self.settings.batch_size
        return torch.cat([self._forward(texts[i : i + size]) for i in range(0, len(texts), size)])

    def probabilities(self, texts: list[str]) -> np.ndarray:
        """Una riga per testo e una colonna per etichetta, nell'ordine del compito."""
        outputs = self._run([preprocess(self.task, text) for text in texts])
        if self.task.name == "irony":
            ironic = outputs.view(-1).sigmoid()
            return torch.stack([1 - ironic, ironic], dim=1).cpu().numpy()
        return outputs.softmax(dim=1).cpu().numpy()

    def fit(self, train: Split, val: Split, checkpoint: Path, seed: int = 42) -> list[dict]:
        """Addestra con early stopping sul macro F1 di validazione e ricarica l'epoca migliore."""
        settings = self.settings
        texts = [preprocess(self.task, text) for text in train.texts]
        labels = list(train.labels)
        if self.task.name == "emotion":
            texts, labels = balance_emotions(texts, labels, seed)
        val_texts = [preprocess(self.task, text) for text in val.texts]
        val_labels = torch.tensor(val.labels, device=self.device)

        optimizer = self._optimizer()
        follows_loss = self.task.name == "irony"
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min" if follows_loss else "max", factor=0.1, patience=3
        )
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda")
        rng = random.Random(seed)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        history, best_saved, best_seen, waiting = [], -1.0, -1.0, 0

        for epoch in range(1, settings.epochs + 1):
            self.model.train()
            order = list(range(len(texts)))
            rng.shuffle(order)
            for start in range(0, len(order), settings.batch_size):
                rows = order[start : start + settings.batch_size]
                if len(rows) < 2:  # la BatchNorm non accetta batch da un solo esempio
                    continue
                target = torch.tensor([labels[i] for i in rows], device=self.device)
                loss = self._loss(self._forward([texts[i] for i in rows]), target)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            outputs = self._run(val_texts)
            val_loss = self._loss(outputs, val_labels).item()
            predicted = self._decide(outputs).cpu().numpy()
            val_f1 = scores(self.task, np.array(val.labels), predicted)["macro_f1"]
            scheduler.step(val_loss if follows_loss else val_f1)
            history.append({"epoch": epoch, "val_loss": val_loss, "val_macro_f1": val_f1})
            print(f"Epoca {epoch}: loss {val_loss:.4f}, macro F1 {val_f1:.4f}", flush=True)

            if val_f1 > best_saved:
                best_saved = val_f1
                self._save(checkpoint)
            if val_f1 > best_seen + settings.min_delta:
                best_seen, waiting = val_f1, 0
            else:
                waiting += 1
                if waiting == settings.patience:
                    break

        self._load(checkpoint)
        return history

    def _save(self, path: Path) -> None:
        # A 16 bit occupa la metà, e safetensors non può contenere codice come i file .pt.
        state = self.model.state_dict()
        save_file({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, path)

    def _load(self, path: Path) -> None:
        self.model.load_state_dict(load_file(path))
