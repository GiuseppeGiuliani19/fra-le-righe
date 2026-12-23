"""Prova sul campo: l'avviso "tono ingannevole" serve davvero sui commenti dei clienti?

Usa i tweet scritti a sei compagnie aeree americane, già divisi in negativi, neutri e positivi da
annotatori umani. I modelli non li hanno mai visti in addestramento e qui non si sceglie niente.
Licenza dei dati: CC BY-NC-SA 4.0. Servono solo per questa verifica, non sono nel progetto.
"""

import csv
import io
import json
import urllib.request
from collections import Counter
from pathlib import Path

from .data import clean
from .experiments import RESULTS
from .triage import MISLEADING, POSITIVE, SIGNALS, Reading

COMMIT = "dec17e9391b767791e3808a655654467605a9d49"
URL = (
    "https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment/resolve/"
    f"{COMMIT}/Tweets.csv"
)
SENTIMENTS = ("negative", "neutral", "positive")


def load_airline(data_dir: Path = Path("data")) -> tuple[list[str], list[str]]:
    """Tweet unici su cui tutti gli annotatori erano d'accordo."""
    path = data_dir / "airline" / "Tweets.csv"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            content = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    rows = csv.DictReader(io.StringIO(path.read_text("utf-8"), newline=""))
    chosen = {}
    for row in rows:
        if float(row["airline_sentiment_confidence"]) == 1 and clean(row["text"]):
            chosen.setdefault(clean(row["text"]), (row["text"], row["airline_sentiment"]))
    texts, sentiments = zip(*chosen.values())
    return list(texts), list(sentiments)


def summarise(readings: list[Reading], sentiments: dict[str, str]) -> dict[str, dict[str, int]]:
    """Quanti commenti negativi, neutri e positivi finiscono sotto ogni segnale."""
    counts = {name: Counter() for name in SIGNALS}
    for reading in readings:
        counts[reading.signal][sentiments[reading.text]] += 1
    return {name: {s: counter[s] for s in SENTIMENTS} for name, counter in counts.items()}


def negative_share(row: dict[str, int]) -> float:
    return row["negative"] / max(sum(row.values()), 1)


def write_field_report(counts: dict[str, dict[str, int]]) -> Path:
    lines = [
        "# Prova sul campo: tweet di clienti a sei compagnie aeree",
        "",
        "Generato da `irorag field-test`. I modelli non hanno mai visto questi tweet.",
        "",
        "| Segnale dell'app | Commenti | Davvero negativi | Neutri | Positivi |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in counts.items():
        total = max(sum(row.values()), 1)
        shares = " | ".join(f"{row[s] / total:.0%}" for s in SENTIMENTS)
        lines.append(f"| {name} | {sum(row.values())} | {shares} |")
    comparison = (
        "Tra i commenti che sembrano positivi, quelli segnalati come ironici sono davvero negativi "
        f"nel {negative_share(counts[MISLEADING]):.0%} dei casi, gli altri nel "
        f"{negative_share(counts[POSITIVE]):.0%}."
    )
    lines += ["", comparison, ""]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "field_test.json").write_text(json.dumps(counts, indent=2), "utf-8")
    path = RESULTS / "field_test.md"
    path.write_text("\n".join(lines), "utf-8")
    return path
