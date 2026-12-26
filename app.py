"""Customer Feedback Analyzer: legge i commenti dei clienti senza farsi ingannare dall'ironia.

In locale: python app.py. Su Hugging Face Spaces parte da sola con la GPU condivisa (ZeroGPU).
"""

import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path

ON_SPACES = "SPACE_ID" in os.environ
if ON_SPACES:
    import spaces  # va importato prima di torch
else:

    class spaces:  # in locale la GPU è già nostra
        @staticmethod
        def GPU(duration):
            return lambda function: function


import gradio as gr
from gradio.utils import get_upload_folder

from irorag import comments
from irorag.llm import LLM, LLM_MODEL
from irorag.pipeline import prepare_app
from irorag.reader import CommentReader
from irorag.tasks import EMOTION
from irorag.triage import MISLEADING, NEGATIVE, POSITIVE, SIGNALS, UNCLEAR

EMOTIONS_IT = {"anger": "rabbia", "joy": "gioia", "optimism": "ottimismo", "sadness": "tristezza"}
LABELS_IT = {**EMOTIONS_IT, "non_irony": "non ironico", "irony": "ironico"}
SIGNAL_HELP = {
    MISLEADING: "sembra positivo, ma potrebbe essere ironico: controllalo",
    NEGATIVE: "esprime rabbia o tristezza",
    UNCLEAR: "i modelli non sono sicuri o non sono d'accordo: leggilo tu",
    POSITIVE: "esprime gioia o ottimismo, senza ironia",
}
EXAMPLES = """\
Wow, third delay this week. You guys are really spoiling me
Huge thanks to Karen at gate 12, she found my son's teddy bear!
Two hours on hold and then the line dropped. I am done with you
So glad I paid extra for a seat that doesn't recline, best trip ever
My suitcase is lost and so are my dad's ashes. Nobody calls me back
Great flight, friendly crew, landed early. See you next month!
Can I change the name on my booking online?
Love how your app logs me out every single time. Brilliant"""

ALL = "Tutti"
TABLE = ["Segnale", "Commento", "Emozione", "Ironia"]
EMPTY_DETAIL = "Scegli una riga della tabella, poi chiedi la spiegazione."

reader: CommentReader | None = None  # caricato una volta sola all'avvio


@spaces.GPU(duration=60)
def classify(texts: list[str]):
    return reader.read(texts)


@spaces.GPU(duration=30)
def explain(reading):
    return reader.explain(reading)


def escape(text: str) -> str:
    """Commenti ed esempi li scrive chiunque: nel Markdown entrano come testo, mai come codice."""
    return "".join(
        c if c.isalnum() or c in " ,;?%" else f"&#{ord(c)};" for c in " ".join(text.split())
    )


def to_rows(readings: list, chosen: str) -> list[list]:
    return [
        [r.signal, r.text, emotion_name(r), f"{r.irony_probability:.0%}"]
        for r in readings
        if chosen in (ALL, r.signal)
    ]


def emotion_name(reading) -> str:
    return f"{EMOTIONS_IT[EMOTION.labels[reading.emotion]]} {reading.emotion_probability:.0%}"


def summary(readings: list) -> str:
    counts = Counter(reading.signal for reading in readings)
    total = "1 commento letto" if len(readings) == 1 else f"{len(readings)} commenti letti"
    lines = [f"**{total}.** In alto quelli da leggere per primi.", ""]
    lines += [f"- **{name}: {counts[name]}**, {SIGNAL_HELP[name]}" for name in SIGNALS]
    return "\n".join(lines)


def export(readings: list) -> str:
    # Dentro la cartella di Gradio, che delete_cache svuota: altrove i commenti resterebbero lì.
    cache = Path(get_upload_folder())
    cache.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=cache)) / "commenti-letti.csv"
    comments.to_csv(TABLE, to_rows(readings, ALL), path)
    return str(path)


def on_read(text: str, file: str | None):
    try:
        texts = comments.from_csv(file) if file else comments.from_text(text)
    except comments.InvalidComments as problem:
        raise gr.Error(str(problem), title="Non riesco a leggere i commenti") from problem
    readings = classify(texts)
    return (
        readings,
        gr.Column(visible=True),
        summary(readings),
        ALL,
        to_rows(readings, ALL),
        gr.DownloadButton(value=export(readings)),
        None,
        EMPTY_DETAIL,
        gr.Button(interactive=False),
        gr.Column(visible=False),
    )


def on_filter(readings: list, chosen: str):
    return to_rows(readings, chosen), None, EMPTY_DETAIL, gr.Button(interactive=False)


def on_select(readings: list, event: gr.SelectData):
    # Il contenuto e non la posizione: chi usa l'app può riordinare la tabella nel browser.
    reading = next(r for r in readings if r.text == event.row_value[1])
    detail = (
        f"> {escape(reading.text)}\n\n**{reading.signal}**: {SIGNAL_HELP[reading.signal]}. "
        f"Emozione: {emotion_name(reading)}. Ironia: {reading.irony_probability:.0%}."
    )
    return reading, detail, gr.Button(interactive=True), gr.Column(visible=False)


def on_explain(reading):
    if reading is None:
        raise gr.Error("Scegli prima una riga della tabella.", title="Nessun commento scelto")
    result = explain(reading)
    label = LABELS_IT[result.task.labels[result.label]]
    opinion = (
        "Il modello linguistico, visti gli esempi, è d'accordo."
        if result.agrees
        else "Il modello linguistico, visti gli esempi, **non è d'accordo**: rileggilo tu."
    )
    text = f"Etichetta: **{label}** ({result.probability:.0%}). {opinion}\n\n{escape(result.text)}"
    rows = [
        [f"[{n}]", example.text, LABELS_IT[result.task.labels[example.label]]]
        for n, example in enumerate(result.examples, start=1)
    ]
    return gr.Column(visible=True), text, rows


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.stone,
    font=["Segoe UI", "Helvetica Neue", "Arial", "sans-serif"],
    font_mono=["Segoe UI", "Helvetica Neue", "Arial", "sans-serif"],  # lo usano le tabelle
    radius_size=gr.themes.sizes.radius_sm,
).set(
    input_placeholder_color="*neutral_500",
    input_placeholder_color_dark="*neutral_300",
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700",
    button_primary_background_fill_hover_dark="*primary_600",
)
CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
#intro h1 { font-size: 1.75rem; line-height: 1.2; margin-bottom: 0.25rem; }
#intro p, #detail, #why, #trust { max-width: 72ch; }
.gradio-container .column, .gradio-container .block { min-width: 0 !important; }
#table td, #table .body-cell { font-variant-numeric: tabular-nums; cursor: pointer; }
/* Sul telefono la tabella scorre di lato, invece di spezzare le parole in colonne strette. */
@media (max-width: 700px) {
  #table, #examples { contain: inline-size; }
  #table .table-container, #examples .table-container { overflow-x: auto !important; }
  #table .table-wrap, #examples .table-wrap { min-width: 600px; }
}
"""
LAUNCH = {
    "theme": THEME,
    "css": CSS,
    "footer_links": ["gradio"],
    "max_file_size": comments.MAX_FILE_BYTES,
}
LIMITS = """
- **La lingua è l'inglese.** I modelli sono addestrati su tweet in inglese: in italiano i risultati
  non sono affidabili.
- **È un aiuto per decidere cosa leggere prima, non un giudizio.** Su 10.268 tweet veri di clienti,
  tra quelli segnalati come "Tono ingannevole" meno della metà (43%) era davvero negativa. "Negativo"
  invece era giusto nel 93% dei casi. Misure e codice sono nel
  [progetto su GitHub](https://github.com/GiuseppeGiuliani19/customer-feedback-analyzer).
- **Non esiste l'emozione "neutra".** Una semplice domanda può finire tra i positivi o i negativi.
- **La spiegazione è scritta dopo la decisione.** È una motivazione plausibile, non la prova di come
  il modello ha ragionato.
- **I commenti arrivano al server per essere letti, ma l'app non li conserva** oltre la sessione. Non
  incollare dati personali che non servono.
"""


def build() -> gr.Blocks:
    with gr.Blocks(
        title="Customer Feedback Analyzer", delete_cache=(1800, 1800), analytics_enabled=False
    ) as demo:
        readings, selected = gr.State([]), gr.State(None)
        gr.Markdown(
            "# Customer Feedback Analyzer\n"
            "Legge i commenti dei clienti e segnala quelli che sembrano complimenti ma sono "
            "ironici. Per ognuno puoi chiedere perché. Commenti in inglese.",
            elem_id="intro",
        )
        text = gr.Textbox(
            label=f"Commenti, uno per riga (massimo {comments.MAX_COMMENTS})",
            placeholder="Wow, third delay this week. You guys are really spoiling me",
            lines=7,
            max_lines=14,
            max_length=comments.MAX_COMMENTS * (comments.MAX_CHARACTERS + 1),
        )
        with gr.Accordion("Oppure carica un CSV", open=False):
            file = gr.File(
                label="File CSV fino a 1 MB: uso la colonna dei commenti",
                file_types=[".csv"],
                type="filepath",
                height=170,
            )
        with gr.Row():
            read_button = gr.Button("Leggi i commenti", variant="primary")
            sample_button = gr.Button("Inserisci commenti di prova")

        with gr.Column(visible=False) as results:
            overview = gr.Markdown()
            chosen = gr.Radio([ALL, *SIGNALS], value=ALL, label="Mostra")
            table = gr.Dataframe(
                headers=TABLE,
                datatype="str",
                interactive=False,
                wrap=True,
                column_widths=["17%", "55%", "17%", "11%"],
                max_height=460,
                label="Commenti, in ordine di lettura",
                elem_id="table",
            )
            download = gr.DownloadButton("Scarica la tabella in CSV", size="sm")
            gr.Markdown("## Perché questo giudizio")
            detail = gr.Markdown(EMPTY_DETAIL, elem_id="detail")
            explain_button = gr.Button(
                "Spiega questo commento", variant="primary", interactive=False
            )
            with gr.Column(visible=False) as why:
                explanation = gr.Markdown(elem_id="why")
                examples = gr.Dataframe(
                    headers=["N.", "Tweet simile già etichettato", "Etichetta"],
                    datatype="str",
                    interactive=False,
                    wrap=True,
                    column_widths=["8%", "72%", "20%"],
                    label="Esempi su cui si basa la spiegazione",
                    elem_id="examples",
                )
        with gr.Accordion("Quanto puoi fidarti", open=False):
            gr.Markdown(LIMITS, elem_id="trust")

        private = {"api_visibility": "private"}
        sample_button.click(lambda: (EXAMPLES, None), None, [text, file], **private)
        read_button.click(
            on_read,
            [text, file],
            [readings, results, overview, chosen, table, download]
            + [selected, detail, explain_button, why],
            **private,
        )
        chosen.input(
            on_filter, [readings, chosen], [table, selected, detail, explain_button], **private
        )
        table.select(on_select, [readings], [selected, detail, explain_button, why], **private)
        explain_button.click(on_explain, selected, [why, explanation, examples], **private)
    return demo.queue(max_size=30, api_open=False)


def main() -> None:
    global reader
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", default=LLM_MODEL)
    parser.add_argument("--share", action="store_true", help="link pubblico temporaneo (Colab)")
    parser.add_argument("--open", action="store_true", help="apre anche il browser")
    args = parser.parse_args()
    prepare_app()
    reader = CommentReader(LLM(args.llm, four_bit=False if ON_SPACES else None))
    build().launch(share=args.share, inbrowser=args.open, **LAUNCH)


if __name__ == "__main__":
    main()
