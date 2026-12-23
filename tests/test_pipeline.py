import json

import pytest

from irorag import experiments, pipeline
from irorag.tasks import TASKS


def test_missing_classifiers_say_which_command_creates_them(tmp_path, monkeypatch):
    chosen = {name: {"classifier": "deberta"} for name in TASKS}
    (tmp_path / "selection.json").write_text(json.dumps(chosen), "utf-8")
    monkeypatch.setattr(experiments, "RESULTS", tmp_path)
    monkeypatch.setattr(pipeline, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(pipeline, "CLASSIFIERS_REPO", None)
    for task in TASKS.values():
        pipeline.index_folder(task).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="irorag train --base deberta"):
        pipeline.prepare_app()
