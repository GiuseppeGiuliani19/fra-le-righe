import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("publish", ROOT / "deploy" / "publish.py")
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)


def test_model_card_names_the_real_repository(tmp_path, monkeypatch):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "selection.json").write_text(json.dumps({}), "utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(publish, "DIST", tmp_path / "dist")
    monkeypatch.setattr(publish, "CLASSIFIERS_REPO", "qualcuno/fra-le-righe")
    card = (publish.prepare_model() / "README.md").read_text("utf-8")
    assert 'hf_hub_download("qualcuno/fra-le-righe"' in card
    assert publish.PLACEHOLDER not in card


def test_only_code_and_choices_go_to_the_space(tmp_path, monkeypatch):
    # Niente tweet, pesi o file locali: i dati si scaricano dalla fonte.
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "selection.json").write_text(json.dumps({}), "utf-8")
    for name in ("deploy", "src", "app.py"):
        copy = shutil.copytree if (ROOT / name).is_dir() else shutil.copy2
        copy(ROOT / name, tmp_path / name)
    monkeypatch.setattr(publish, "ROOT", tmp_path)
    monkeypatch.setattr(publish, "DIST", tmp_path / "dist")
    folder = publish.prepare_space()
    files = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    code = {name for name in files if name.startswith("irorag/") and name.endswith(".py")}
    assert code
    assert files - code == {"app.py", "README.md", "requirements.txt", "results/selection.json"}
