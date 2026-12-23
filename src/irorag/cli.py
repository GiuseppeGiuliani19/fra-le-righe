"""Comandi: prepare, train, score-classifiers, score-llm, report, field-test, ask."""

import argparse
import json
import sys

from . import experiments
from .classifier import BASE_MODELS, Classifier
from .data import load
from .index import EMBEDDING_MODEL, Embedder, ExampleIndex
from .pipeline import build_index, classifier_path, index_folder
from .tasks import TASKS


def evaluation_splits(splits: dict) -> dict:
    return {name: split for name, split in splits.items() if name != "train"}


def prepare(args) -> None:
    embedder = Embedder(args.embedding_model)
    for task in args.tasks:
        print(task.name, build_index(task, embedder))


def train(args) -> None:
    from transformers import set_seed

    for task in args.tasks:
        splits = load(task)
        set_seed(args.seed)
        classifier = Classifier(task, args.base)
        path = classifier_path(task, args.base)
        history = classifier.fit(splits["train"], splits["val"], path, args.seed)
        experiments.RESULTS.mkdir(exist_ok=True)
        log = experiments.RESULTS / f"training_{task.name}_{args.base}.json"
        log.write_text(json.dumps(history, indent=2), "utf-8")


def score_classifiers(args) -> None:
    for task in args.tasks:
        splits = evaluation_splits(load(task))
        for base in BASE_MODELS:
            if not classifier_path(task, base).exists():
                print(f"{task.name}: manca {base}, lancia `irorag train --base {base}`")
                continue
            classifier = Classifier(task, base, classifier_path(task, base))
            for name, split in splits.items():
                experiments.save(task, name, split, {base: [classifier.probabilities(split.texts)]})


def embed_splits(task, splits: dict) -> tuple[ExampleIndex, dict]:
    """Indice del compito e vettori degli split. Va chiamata prima di caricare l'LLM."""
    index = ExampleIndex.load(index_folder(task))
    embedder = Embedder(index.embedding_model)
    vectors = {name: embedder(split.texts) for name, split in splits.items()}
    embedder.free()  # con 4 GB di memoria video la GPU serve tutta all'LLM
    return index, vectors


def score_llm(args) -> None:
    from .llm import LLM

    splits = {task.name: evaluation_splits(load(task)) for task in args.tasks}
    embedded = {task.name: embed_splits(task, splits[task.name]) for task in args.tasks}
    llm = LLM(args.llm)
    for task in args.tasks:
        index, vectors = embedded[task.name]
        val = splits[task.name]["val"]
        examples = experiments.explore(llm, task, index, vectors["val"], val)
        experiments.update_selection(
            task, examples=examples, llm=llm.model_name, four_bit=llm.four_bit
        )
        # Sulla validazione gli esempi a caso servono solo a scegliere una soglia, e il RAG c'è già.
        # Il test con gli hashtag rivelatori mostra un effetto: non serve ripeterlo a caso.
        plans = {
            "val": (("knn", "zero", "random"), (0,)),
            "test": (("knn", "zero", "random", "rag"), experiments.RANDOM_SEEDS),
            "test_raw": (("knn", "zero", "rag"), ()),
        }
        for name, split in splits[task.name].items():
            names, seeds = plans[name]
            runs = experiments.run_systems(
                llm, task, index, vectors[name], split, examples, names, seeds
            )
            experiments.save(task, name, split, runs)
            print(f"{task.name}/{name} fatto", flush=True)


def report(args) -> None:
    for task in args.tasks:
        experiments.choose(task)
    print(experiments.write_report().read_text("utf-8"))


def field_test(args) -> None:
    from .fieldtest import load_airline, summarise, write_field_report
    from .llm import LLM
    from .reader import CommentReader

    texts, sentiments = load_airline()
    readings = CommentReader(LLM(args.llm)).read(texts)  # lo stesso motore dell'app
    counts = summarise(readings, dict(zip(texts, sentiments, strict=True)))
    print(write_field_report(counts).read_text("utf-8"))


def ask(args) -> None:
    from .llm import LLM
    from .pipeline import Rag

    rag = Rag(LLM(args.llm))
    for task in args.tasks:
        result = rag.analyse(task, args.tweet)
        print(f"\n{task.name}: {task.words[result.label]}\n{result.explanation}\n")
        for n, example in enumerate(result.examples, start=1):
            print(f"  [{n}] {example.score:.2f} {task.words[example.label]}: {example.text}")


def main() -> None:
    from .llm import LLM_MODEL

    sys.stdout.reconfigure(encoding="utf-8")  # la console di Windows non digerisce le emoji
    parser = argparse.ArgumentParser(prog="irorag", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(name, function, help_text, uses_llm=False):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(function=function)
        sub.add_argument("--task", choices=TASKS, help="un solo compito (predefinito: entrambi)")
        if uses_llm:
            sub.add_argument("--llm", default=LLM_MODEL, help="modello di Hugging Face")
        return sub

    sub = command("prepare", prepare, "scarica i dati e costruisce gli indici")
    sub.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    sub = command("train", train, "addestra i classificatori")
    sub.add_argument("--base", choices=BASE_MODELS, default="twitter")
    sub.add_argument("--seed", type=int, default=42)
    command("score-classifiers", score_classifiers, "probabilità dei classificatori")
    command("score-llm", score_llm, "probabilità di LLM e RAG", uses_llm=True)
    command("report", report, "sceglie sulla validazione e scrive results/report.md")
    command("field-test", field_test, "prova l'app su tweet di clienti veri", uses_llm=True)
    sub = command("ask", ask, "analizza un tweet", uses_llm=True)
    sub.add_argument("tweet")

    args = parser.parse_args()
    args.tasks = [TASKS[args.task]] if args.task else list(TASKS.values())
    args.function(args)


if __name__ == "__main__":
    main()
