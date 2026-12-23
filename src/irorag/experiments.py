"""Gli esperimenti: calcola le probabilità di ogni sistema, sceglie sulla validazione, riferisce.

Le probabilità si salvano, così il rapporto si riscrive in un attimo senza rifare i calcoli.
"""

import json
from pathlib import Path

import numpy as np

from . import prompts
from .data import Split
from .decision import blend, choose_threshold, choose_weight, decide
from .index import Example, ExampleIndex, vote
from .metrics import bootstrap_difference, scores
from .tasks import TASKS, Task

RESULTS = Path("results")
RANDOM_SEEDS = (0, 1, 2)
VARIANTS = tuple((mode, k) for mode in ("nearest", "balanced") for k in (4, 8, 16))
KNN_NEIGHBOURS = 16
CLASSIFIERS = ("roberta", "deberta", "twitter")
SYSTEMS = {
    "roberta": "RoBERTa dei notebook",
    "deberta": "DeBERTa-v3",
    "twitter": "RoBERTa pre-addestrato sui tweet",
    "knn": "Solo retrieval, voto dei vicini",
    "zero": "LLM senza esempi",
    "random": "LLM con esempi a caso",
    "rag": "LLM con esempi recuperati (RAG)",
    "blend": "Ibrido: miglior classificatore + RAG",
}
SPLIT_TITLES = {
    ("irony", "test"): "Ironia, test senza hashtag rivelatori (risultato principale)",
    ("irony", "test_raw"): "Ironia, test originale con `#irony`, `#sarcasm`, `#not` (falsato)",
    ("emotion", "test"): "Emozioni, test",
}


# --- Probabilità salvate -------------------------------------------------------------------


def _path(task: Task, split_name: str) -> Path:
    return RESULTS / "predictions" / f"{task.name}_{split_name}.json"


def save(task: Task, split_name: str, split: Split, new: dict[str, list[np.ndarray]]) -> None:
    """Aggiunge i sistemi appena calcolati a quelli già salvati. Ogni sistema ha una o più prove."""
    path = _path(task, split_name)
    content = {"gold": split.labels, "systems": {}}
    if path.exists():
        content = json.loads(path.read_text("utf-8"))
        if content["gold"] != split.labels:
            raise ValueError(f"{path} viene da dati diversi: cancellalo e rilancia")
    for name, runs in new.items():
        # Senza arrotondare: per un LLM 0,99999 e 0,9999999 sono risposte ben diverse.
        content["systems"][name] = [np.asarray(run, float).tolist() for run in runs]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), "utf-8")


def saved(task: Task, split_name: str) -> tuple[np.ndarray, dict[str, list[np.ndarray]]]:
    content = json.loads(_path(task, split_name).read_text("utf-8"))
    systems = {name: [np.array(r) for r in runs] for name, runs in content["systems"].items()}
    return np.array(content["gold"]), systems


# --- Sistemi con l'LLM ---------------------------------------------------------------------


def retrieve(index: ExampleIndex, task: Task, vectors, mode: str, k: int) -> list[list[Example]]:
    if mode == "balanced":
        return index.balanced(vectors, k, len(task.labels))
    return index.similar(vectors, k)


def classify(llm, task: Task, texts: list[str], examples: list | None):
    examples = examples or [()] * len(texts)
    messages = [prompts.classification(task, t, e) for t, e in zip(texts, examples, strict=True)]
    return llm.classify(messages, task.words)


def explore(llm, task: Task, index: ExampleIndex, vectors, val: Split) -> dict:
    """Prova sulla validazione tutti i modi di scegliere gli esempi e tiene il migliore."""
    gold = np.array(val.labels)
    runs, quality = {}, {}
    for mode, k in VARIANTS:
        examples = retrieve(index, task, vectors, mode, k)
        probabilities = classify(llm, task, val.texts, examples)
        labels = decide(probabilities, choose_threshold(task, gold, probabilities))
        name = f"rag_{mode}_{k}"
        runs[name] = [probabilities]
        quality[mode, k] = scores(task, gold, labels)["macro_f1"]
        print(f"{task.name} {name}: macro F1 {quality[mode, k]:.4f}", flush=True)
    mode, k = max(quality, key=quality.get)
    runs["rag"] = runs[f"rag_{mode}_{k}"]
    save(task, "val", val, runs)
    return {"mode": mode, "k": k}


def run_systems(
    llm,
    task: Task,
    index: ExampleIndex,
    vectors,
    split: Split,
    examples: dict,
    names: tuple[str, ...],
    seeds: tuple[int, ...] = RANDOM_SEEDS,
) -> dict[str, list[np.ndarray]]:
    """Probabilità dei sistemi richiesti tra knn, zero, random e rag."""
    mode, k = examples["mode"], examples["k"]
    runs = {}
    if "knn" in names:
        neighbours = index.similar(vectors, KNN_NEIGHBOURS)
        runs["knn"] = [np.array([vote(row, len(task.labels)) for row in neighbours])]
    if "zero" in names:
        runs["zero"] = [classify(llm, task, split.texts, None)]
    if "random" in names:
        runs["random"] = [
            classify(llm, task, split.texts, index.random(len(split), k, seed)) for seed in seeds
        ]
    if "rag" in names:
        retrieved = retrieve(index, task, vectors, mode, k)
        runs["rag"] = [classify(llm, task, split.texts, retrieved)]
    return runs


# --- Scelte sulla validazione --------------------------------------------------------------


def selection_path() -> Path:
    return RESULTS / "selection.json"


def read_selection() -> dict:
    path = selection_path()
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def update_selection(task: Task, **values) -> None:
    selection = read_selection()
    selection.setdefault(task.name, {}).update(values)
    RESULTS.mkdir(exist_ok=True)
    selection_path().write_text(json.dumps(selection, indent=2), "utf-8")


def choose(task: Task) -> dict:
    """Soglie, miglior classificatore e peso dell'ibrido, guardando solo la validazione."""
    gold, runs = saved(task, "val")
    thresholds, quality = {}, {}
    for name in SYSTEMS:
        if name in runs:
            mean = np.mean(runs[name], axis=0)
            thresholds[name] = choose_threshold(task, gold, mean)
            quality[name] = scores(task, gold, decide(mean, thresholds[name]))["macro_f1"]
    trained = [name for name in CLASSIFIERS if name in quality]
    classifier = max(trained, key=quality.get) if trained else None
    weight = None
    if classifier and "rag" in runs:
        first, second = runs[classifier][0], runs["rag"][0]
        weight, thresholds["blend"] = choose_weight(task, gold, first, second)
        mixed = decide(blend(first, second, weight), thresholds["blend"])
        quality["blend"] = scores(task, gold, mixed)["macro_f1"]
    update_selection(
        task,
        thresholds=thresholds,
        classifier=classifier,
        blend_weight=weight,
        val_macro_f1={name: round(value, 4) for name, value in quality.items()},
    )
    return read_selection()[task.name]


def labels_by_system(task: Task, split_name: str, selection: dict) -> tuple[np.ndarray, dict]:
    gold, runs = saved(task, split_name)
    classifier, weight = selection["classifier"], selection["blend_weight"]
    if weight is not None and {classifier, "rag"} <= runs.keys():
        runs["blend"] = [blend(runs[classifier][0], runs["rag"][0], weight)]
    thresholds = selection["thresholds"]
    return gold, {
        name: [decide(run, thresholds[name]) for run in runs[name]]
        for name in SYSTEMS
        if name in runs and name in thresholds
    }


# --- Rapporto ------------------------------------------------------------------------------


def _number(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


def _table(task: Task, gold: np.ndarray, labels: dict[str, list[np.ndarray]]) -> list[str]:
    metrics = {"macro_f1": "Macro F1", "accuracy": "Accuratezza"}
    if task.positive is not None:
        metrics["f1_positive"] = "F1 classe ironica"
    lines = [
        f"| Sistema | {' | '.join(metrics.values())} |",
        f"|---|{'---:|' * len(metrics)}",
    ]
    for name, runs in labels.items():
        rows = [scores(task, gold, run) for run in runs]
        cells = []
        for metric in metrics:
            values = [row[metric] for row in rows]
            spread = f" ± {_number(np.std(values, ddof=1))}" if len(values) > 1 else ""
            cells.append(_number(np.mean(values)) + spread)
        lines.append(f"| {SYSTEMS[name]} | {' | '.join(cells)} |")
    return lines


def _differences(task: Task, gold: np.ndarray, labels: dict, reference: str) -> list[str]:
    lines = []
    for name, runs in labels.items():
        if name == reference:
            continue
        d = bootstrap_difference(task, gold, labels[reference], runs)
        certain = d["low"] > 0 or d["high"] < 0
        interval = f"{d['difference']:+.3f} [{d['low']:+.3f}; {d['high']:+.3f}]".replace(".", ",")
        verdict = "" if certain else ", non distinguibile dal caso"
        lines.append(f"- rispetto a *{SYSTEMS[name]}*: {interval}{verdict}")
    return lines


def write_report() -> Path:
    lines = [
        "# Risultati",
        "",
        "Generato da `irorag report`. Soglie, esempi e pesi sono scelti sulla validazione.",
        "",
    ]
    selection = read_selection()
    for (task_name, split_name), title in SPLIT_TITLES.items():
        task = TASKS[task_name]
        if not _path(task, split_name).exists() or task_name not in selection:
            continue
        gold, labels = labels_by_system(task, split_name, selection[task_name])
        lines += [f"## {title}", "", f"{len(gold)} tweet.", "", *_table(task, gold, labels), ""]
        for reference in ("rag", "blend"):
            if reference in labels:
                lines += [f"Differenza di macro F1 di *{SYSTEMS[reference]}*, intervallo al 95%:"]
                lines += ["", *_differences(task, gold, labels, reference), ""]
    path = RESULTS / "report.md"
    path.write_text("\n".join(lines), "utf-8")
    return path
