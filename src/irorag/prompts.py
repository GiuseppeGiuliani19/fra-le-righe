"""Costruisce i messaggi per l'LLM: classificazione e spiegazione."""

from .data import clean
from .index import Example
from .tasks import Task


def _format(example: Example, task: Task) -> str:
    return f"Tweet: {clean(example.text)}\nLabel: {task.words[example.label]}"


def classification(task: Task, tweet: str, examples: list[Example] = ()) -> list[dict]:
    """Senza esempi è lo zero-shot; con esempi a caso o recuperati cambia solo quel blocco."""
    options = ", ".join(f'"{word}"' for word in task.words)
    system = f"{task.instruction} Answer with exactly one label: {options}."
    parts = []
    if examples:
        # Il più simile per ultimo, cioè il più vicino alla domanda.
        blocks = [_format(example, task) for example in reversed(examples)]
        parts.append("Labelled examples:\n\n" + "\n\n".join(blocks) + "\n\nNow label this one.")
    parts.append(f"Tweet: {clean(tweet)}\nLabel:")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def explanation(
    task: Task, tweet: str, label: int, examples: list[Example], language: str = "Italian"
) -> list[dict]:
    """Chiede di motivare un'etichetta già decisa, citando gli esempi per numero."""
    numbered = "\n\n".join(
        f"[{n}] {_format(example, task)}" for n, example in enumerate(examples, start=1)
    )
    system = (
        f"{task.instruction} You explain a decision that has already been taken. "
        f"Write 2 or 3 short sentences in {language}. Quote the words of the tweet that support "
        "the label exactly as written, never translated. Mention a retrieved example by its "
        "number, like [2], only if it really helps. "
        "If the clues are weak or the examples disagree, say so. Do not invent context."
    )
    user = (
        f"Retrieved examples:\n\n{numbered}\n\n"
        f"Tweet to explain: {clean(tweet)}\nAssigned label: {task.words[label]}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
