import json

from irorag import experiments, pipeline
from irorag.tasks import TASKS


def test_only_missing_classifiers_are_downloaded(tmp_path, monkeypatch):
    chosen = {name: {"classifier": "deberta"} for name in TASKS}
    (tmp_path / "selection.json").write_text(json.dumps(chosen), "utf-8")
    monkeypatch.setattr(experiments, "RESULTS", tmp_path)
    monkeypatch.setattr(pipeline, "ARTIFACTS", tmp_path)
    downloaded = []
    monkeypatch.setattr(
        pipeline, "hf_hub_download", lambda repo, name, local_dir: downloaded.append((repo, name))
    )
    for task in TASKS.values():
        pipeline.index_folder(task).mkdir(parents=True)
    ready = pipeline.classifier_path(TASKS["irony"], "deberta")
    ready.parent.mkdir()
    ready.touch()
    pipeline.prepare_app()
    assert downloaded == [(pipeline.CLASSIFIERS_REPO, "emotion_deberta.safetensors")]
