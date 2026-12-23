"""Prepara i pesi e l'app per Hugging Face e, se richiesto, li pubblica.

python deploy/publish.py            # prepara soltanto, in dist/
python deploy/publish.py --upload   # pubblica, dopo `hf auth login`
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi

from irorag.experiments import RESULTS, read_selection
from irorag.pipeline import CLASSIFIERS_REPO, classifier_path
from irorag.tasks import TASKS

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
PLACEHOLDER = "REPO_HUGGING_FACE"  # nella scheda del modello


def prepare_model() -> Path:
    folder = DIST / "model"
    shutil.copytree(ROOT / "deploy" / "model", folder)
    card = folder / "README.md"
    text = card.read_text("utf-8").replace(PLACEHOLDER, CLASSIFIERS_REPO or PLACEHOLDER)
    card.write_text(text, "utf-8")
    for name, chosen in read_selection().items():
        shutil.copy2(ROOT / classifier_path(TASKS[name], chosen["classifier"]), folder)
    return folder


def prepare_space() -> Path:
    folder = DIST / "space"
    shutil.copytree(ROOT / "deploy" / "space", folder)
    shutil.copytree(
        ROOT / "src" / "irorag", folder / "irorag", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(ROOT / "app.py", folder)
    (folder / RESULTS).mkdir()
    shutil.copy2(ROOT / RESULTS / "selection.json", folder / RESULTS)
    return folder


def upload(model: Path, space: Path) -> None:
    if CLASSIFIERS_REPO is None:
        raise SystemExit("Scrivi prima il tuo repository in CLASSIFIERS_REPO, in pipeline.py")
    api = HfApi()
    api.create_repo(CLASSIFIERS_REPO, exist_ok=True)
    api.upload_folder(repo_id=CLASSIFIERS_REPO, folder_path=model)
    # Stesso nome per entrambi: su Hugging Face modelli e Space hanno indirizzi separati.
    api.create_repo(
        CLASSIFIERS_REPO,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="zero-a10g",
        exist_ok=True,
    )
    api.upload_folder(repo_id=CLASSIFIERS_REPO, repo_type="space", folder_path=space)
    print(f"https://huggingface.co/spaces/{CLASSIFIERS_REPO}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true", help="pubblica su Hugging Face")
    args = parser.parse_args()
    shutil.rmtree(DIST, ignore_errors=True)
    folders = prepare_model(), prepare_space()
    for folder in folders:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            print(f"{path.relative_to(DIST)}  {path.stat().st_size / 1e6:.2f} MB")
    if args.upload:
        upload(*folders)


if __name__ == "__main__":
    main()
