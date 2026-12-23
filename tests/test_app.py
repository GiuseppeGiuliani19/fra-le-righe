import html
from types import SimpleNamespace

import gradio as gr
import numpy as np
import pytest
from gradio.route_utils import delete_files_created_by_app

import app
from irorag.index import Example
from irorag.reader import Explanation
from irorag.tasks import IRONY
from irorag.triage import MISLEADING, NEGATIVE, POSITIVE, read


class FakeReader:
    """Riconosce tutto dalla prima lettera: i = ironico, n = negativo, altro = positivo."""

    def read(self, comments):
        emotions = np.array(
            [[0.9, 0.05, 0, 0.05] if c[0] == "n" else [0.05, 0.9, 0, 0.05] for c in comments]
        )
        ironies = np.array([0.8 if c[0] == "i" else 0.1 for c in comments])
        return read(comments, emotions, ironies, [c[0] == "i" or None for c in comments])

    def explain(self, reading):
        example = Example("<b>simile</b>", 1, 0.9)
        return Explanation(IRONY, 1, 0.8, False, "Vedi [1](http://truffa) <img src=x>", [example])


@pytest.fixture(autouse=True)
def fake_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "reader", FakeReader())
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio"))


def test_reading_orders_counts_and_exports():
    readings, _, summary, _, rows, *_ = app.on_read("positivo\nnegativo\nironico", None)
    assert [row[0] for row in rows] == [MISLEADING, NEGATIVE, POSITIVE]
    assert rows[0] == [MISLEADING, "ironico", "gioia 90%", "80%"]
    assert "3 commenti letti" in summary
    assert f"{MISLEADING}: 1" in summary
    assert len(readings) == 3
    with open(app.export(readings), encoding="utf-8-sig") as file:
        assert file.read().splitlines()[1] == f"{MISLEADING};ironico;gioia 90%;80%"


def test_bad_input_becomes_a_readable_error():
    with pytest.raises(gr.Error, match="nessun commento"):
        app.on_read("  ", None)


def pick(readings, text):
    return app.on_select(readings, SimpleNamespace(row_value=["", text, "", ""]))


def test_selection_uses_the_row_content_not_its_position():
    readings = app.on_read("positivo\nnegativo\nironico", None)[0]
    reading, detail, *_ = pick(readings, "negativo")
    assert reading.signal == NEGATIVE
    assert "negativo" in detail


def test_filter_keeps_only_the_chosen_signal():
    readings = app.on_read("positivo\nnegativo\nironico", None)[0]
    assert [row[1] for row in app.on_filter(readings, POSITIVE)[0]] == ["positivo"]
    assert len(app.on_filter(readings, app.ALL)[0]) == 3


def test_text_from_outside_never_becomes_markup():
    reading = app.on_read("ironico <script>alert(1)</script> ![x](http://spia)", None)[0][0]
    detail = pick([reading], reading.text)[1]
    _, explanation, _ = app.on_explain(reading)
    for text in (detail, explanation):
        assert "<script" not in text
        assert "<img" not in text
        assert "](" not in text


def test_escaped_text_reads_the_same_once_rendered():
    text = 'l\'app è *ottima* & costa <10€, dice "Karen" 😂'
    assert html.unescape(app.escape(text)) == text
    assert "'" not in app.escape(text)


def test_disagreement_of_the_llm_is_shown():
    reading = app.on_read("ironico", None)[0][0]
    assert "non è d'accordo" in app.on_explain(reading)[1]


def test_exported_comments_do_not_stay_on_the_server(tmp_path):
    demo = app.build()
    button = next(b for b in demo.blocks.values() if isinstance(b, gr.DownloadButton))
    button.move_resource_to_block_cache(app.export(FakeReader().read(["ironico"])))
    assert list(tmp_path.rglob("*.csv"))
    delete_files_created_by_app(demo, None)  # quello che Gradio fa ogni mezz'ora
    assert not list(tmp_path.rglob("*.csv"))


def test_the_page_builds():
    assert app.build() is not None
