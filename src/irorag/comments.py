"""Legge i commenti incollati o caricati e scrive il risultato. Qui entra testo di chiunque."""

import csv
import io
from pathlib import Path

MAX_COMMENTS = 200
MAX_CHARACTERS = 500
MAX_FILE_BYTES = 1_000_000
TEXT_COLUMNS = ("commento", "commenti", "testo", "recensione", "comment", "text", "review", "tweet")


class InvalidComments(ValueError):
    """Problema da spiegare a chi usa l'app; il messaggio si può mostrare così com'è."""


def _checked(comments: list[str]) -> list[str]:
    comments = [" ".join(comment.replace("\0", "").split()) for comment in comments]
    comments = [comment for comment in comments if comment]
    if not comments:
        raise InvalidComments("Non ho trovato nessun commento da leggere.")
    if len(comments) > MAX_COMMENTS:
        raise InvalidComments(
            f"Sono {len(comments)} commenti: il massimo è {MAX_COMMENTS} per volta."
        )
    return [comment[:MAX_CHARACTERS] for comment in comments]


def from_text(text: str) -> list[str]:
    """Un commento per riga."""
    return _checked(text.splitlines())


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")  # il CSV salvato da Excel in Europa


def from_csv(path: str | Path) -> list[str]:
    """Prende la colonna dei commenti: quella con un nome noto, altrimenti la più lunga."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise InvalidComments("Carica un file CSV.")
    if not path.exists():
        raise InvalidComments("Il file caricato è già stato cancellato: caricalo di nuovo.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise InvalidComments("Il file supera 1 MB: dividilo in più parti.")
    content = _decode(path.read_bytes())
    first_line = content.split("\n", 1)[0]
    delimiter = max(",;\t", key=first_line.count)
    try:
        rows = [row for row in csv.reader(io.StringIO(content), delimiter=delimiter) if any(row)]
    except csv.Error as error:
        raise InvalidComments("Il file non è un CSV leggibile.") from error
    if not rows:
        raise InvalidComments("Il file è vuoto.")

    header = [name.strip().lower() for name in rows[0]]
    known = [header.index(name) for name in TEXT_COLUMNS if name in header]
    if known:
        column, rows = known[0], rows[1:]
    else:
        width = max(len(row) for row in rows)
        lengths = [sum(len(row[i]) for row in rows if i < len(row)) for i in range(width)]
        column = lengths.index(max(lengths))
    return _checked([row[column] for row in rows if column < len(row)])


def _safe_cell(value: str) -> str:
    """Excel esegue come formula una cella che inizia così: un apostrofo la rende testo."""
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def to_csv(header: list[str], rows: list[list], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows([[_safe_cell(str(value)) for value in row] for row in rows])
