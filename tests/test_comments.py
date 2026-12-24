import csv

import pytest

from irorag import comments
from irorag.comments import InvalidComments, from_csv, from_text, to_csv


def write(folder, content, name="commenti.csv", encoding="utf-8"):
    path = folder / name
    path.write_bytes(content.encode(encoding))
    return path


def test_from_text_reads_one_comment_per_line():
    assert from_text("  Great   service \n\n  Late again\n") == ["Great service", "Late again"]


@pytest.mark.parametrize("text", ["", "  \n \n"])
def test_empty_input_is_explained(text):
    with pytest.raises(InvalidComments, match="nessun commento"):
        from_text(text)


def test_limits_on_number_and_length():
    with pytest.raises(InvalidComments, match="massimo"):
        from_text("ciao\n" * (comments.MAX_COMMENTS + 1))
    assert len(from_text("a" * 10_000)[0]) == comments.MAX_CHARACTERS


def test_csv_uses_the_column_with_a_known_name(tmp_path):
    content = "id;Testo;note\n1;Great;a very long note that is not the comment\n2;Late;x\n"
    assert from_csv(write(tmp_path, content)) == ["Great", "Late"]


def test_csv_without_header_uses_the_longest_column(tmp_path):
    assert from_csv(write(tmp_path, '1,"Late, again"\n2,Lovely crew\n')) == [
        "Late, again",
        "Lovely crew",
    ]


def test_csv_saved_by_excel_with_accents(tmp_path):
    path = write(tmp_path, "commento\nCaffè freddo\n", encoding="cp1252")
    assert from_csv(path) == ["Caffè freddo"]


def test_csv_refuses_other_files_and_big_ones(tmp_path, monkeypatch):
    with pytest.raises(InvalidComments, match="CSV"):
        from_csv(write(tmp_path, "x", name="virus.exe"))
    monkeypatch.setattr(comments, "MAX_FILE_BYTES", 3)
    with pytest.raises(InvalidComments, match="1 MB"):
        from_csv(write(tmp_path, "commento\nciao\n"))


def test_csv_already_cleaned_up_is_explained(tmp_path):
    # L'app cancella i file caricati dopo mezz'ora, anche se la pagina è ancora aperta.
    with pytest.raises(InvalidComments, match="caricalo di nuovo"):
        from_csv(tmp_path / "sparito.csv")


def test_export_neutralises_formulas(tmp_path):
    path = tmp_path / "out.csv"
    to_csv(["Commento", "Ironia"], [['=HYPERLINK("http://x")', 0.5], [" @SUM(A1)", 1]], path)
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file, delimiter=";"))
    assert rows[1] == ['\'=HYPERLINK("http://x")', "0.5"]
    assert rows[2][0].startswith("'")
