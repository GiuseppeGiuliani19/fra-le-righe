# Customer Feedback Analyzer

> *"Wow, third delay this week. You guys are really spoiling me"*

Per un classificatore di emozioni questo cliente è contento. **Customer Feedback Analyzer** legge i
commenti dei clienti in inglese, segnala quelli che sembrano complimenti ma potrebbero essere
ironici e spiega perché.

**[Prova l'app e rifai gli esperimenti su Colab](https://colab.research.google.com/github/GiuseppeGiuliani19/customer-feedback-analyzer/blob/main/notebooks/customer_feedback_analyzer.ipynb)**

![L'app con otto commenti di esempio: tre sono segnalati come "Tono ingannevole" e per uno c'è la spiegazione](docs/app.jpg)

Il progetto riparte da due miei notebook della magistrale,
[Irony_code](https://github.com/GiuseppeGiuliani19/Irony_code) ed
[Emotion_Code](https://github.com/GiuseppeGiuliani19/Emotion_Code), e aggiunge un RAG: cerca i tweet
etichettati più simili e li passa a un LLM open. La domanda è se questo **aiuti davvero**.

## In breve

- **Recuperare esempi simili aiuta davvero l'LLM.** Rispetto allo stesso numero di esempi a caso il
  macro F1 sale di 0,061 sull'ironia e di 0,034 sulle emozioni, e non è fortuna.
- **Un LLM mai addestrato su questi dati arriva vicino ai classificatori addestrati**, ma non li
  supera: 0,704 contro 0,731 sull'ironia, 0,782 contro 0,803 sulle emozioni. Con questi test la
  differenza non si distingue dal caso.
- **Insieme funzionano meglio che da soli.** Su commenti di clienti veri l'avviso di ironia del solo
  classificatore era giusto nel 26% dei casi; chiedendo conferma al RAG si sale al 43%. È ancora
  meno della metà: l'app aiuta a scegliere cosa rileggere, non decide.

## Come funziona

```
commenti ─┬─► classificatore di emozioni ─┐
          └─► classificatore di ironia ───┴─► negativo, positivo o da rileggere
                                              │
                                              │ se sembra positivo ma ironico
                                              ▼
          indice FAISS ──► tweet simili già etichettati ──► LLM ──► conferma: tono ingannevole
                                                                └─► spiegazione, su richiesta
```

- **I classificatori leggono tutto.** Con le conferme dell'LLM, 200 commenti veri richiedono 17
  secondi su una RTX 3050 da portatile.
- **L'LLM interviene solo sui casi sospetti.** Il classificatore da solo scambia per ironia anche i
  ringraziamenti entusiasti. L'avviso scatta se l'LLM, visti gli esempi, è d'accordo; altrimenti il
  commento finisce tra quelli da rileggere.
- **L'LLM non risponde a testo libero:** si confrontano i punteggi che dà alle sole etichette previste,
  quindi il risultato è ripetibile.
- **La spiegazione è scritta dopo la decisione**, citando gli esempi recuperati. È una motivazione
  plausibile, non la prova di come il modello ha ragionato.

## Risultati

Macro F1 sul test, più alto è meglio:

| Sistema | Ironia | Emozioni |
|---|---:|---:|
| RoBERTa dei notebook | 0,715 | 0,803 |
| DeBERTa-v3, *usato nell'app* | 0,731 | 0,801 |
| RoBERTa pre-addestrato sui tweet | 0,724 | 0,785 |
| Solo retrieval, voto dei vicini | 0,632 | 0,689 |
| LLM senza esempi | 0,680 | 0,744 |
| LLM con esempi a caso | 0,643 | 0,748 |
| **LLM con esempi recuperati (RAG)** | 0,704 | 0,782 |
| DeBERTa + RAG | 0,730 | 0,806 |

- Il RAG batte gli esempi a caso di 0,061 [0,035; 0,089] sull'ironia e di 0,034 [0,014; 0,056] sulle
  emozioni.
- Rispetto a nessun esempio il guadagno è chiaro sulle emozioni (0,038 [0,015; 0,065]) ma non
  sull'ironia (0,024 [-0,009; 0,055]). Lì gli esempi sbagliati fanno peggio di nessun esempio.
- Né il RAG da solo né la sua unione con DeBERTa si distinguono dai tre classificatori. DeBERTa è
  nell'app perché era il migliore sulla validazione in entrambi i compiti.

Regole del confronto: soglie, numero di esempi e modello migliore si scelgono solo sulla
validazione, mai guardando il test; ogni differenza ha un intervallo bootstrap al 95%.
Tutte le tabelle sono in [results/report.md](results/report.md).

### Sui commenti di clienti veri

Prova su 10.268 tweet scritti a sei compagnie aeree americane, che i modelli non hanno mai visto e già
divisi in negativi, neutri e positivi da annotatori umani:

| Segnale dell'app | Commenti | Davvero negativi | Neutri | Positivi |
|---|---:|---:|---:|---:|
| Tono ingannevole | 360 | 43% | 12% | 44% |
| Negativo | 7.007 | 93% | 7% | 1% |
| Da rileggere | 817 | 33% | 19% | 47% |
| Positivo | 2.084 | 19% | 40% | 42% |

- **"Negativo" è affidabile, "Tono ingannevole" molto meno:** più di metà degli avvisi è falsa. Resta
  utile per scegliere cosa controllare, perché tra i "Positivo" i negativi sono il 19%.
- **La conferma del RAG conta.** Con il solo classificatore gli avvisi erano 873 e quelli giusti il
  26%. La regola è stata aggiunta dopo aver visto quel risultato, scegliendola sui dati dell'ironia:
  il 43% va quindi letto con un po' di prudenza.
- **I neutri finiscono dove capita**, perché nei dati di addestramento non esistono.

## Cosa ho trovato nei dati e nei notebook

- **Il test dell'ironia contiene la risposta.** I dati sono
  [TweetEval](https://github.com/cardiffnlp/tweeteval). Chi li ha creati ha tolto `#irony`,
  `#sarcasm` e `#not` da train e validazione, ma nel test ci sono ancora: li hanno tutti i 311 tweet
  ironici e 120 dei 473 non ironici. La regola "se c'è l'hashtag è ironico" ottiene da sola F1 0,838
  sulla classe ironica. Qui il risultato principale usa il test senza quei tre hashtag.
- **Il risultato salvato nel notebook dell'ironia non è di RoBERTa.** Il codice scrive
  `roberta-base`, ma i token stampati arrivano all'id 96974, oltre il vocabolario di RoBERTa, e
  coincidono con quelli di DeBERTa-v3. Per questo il confronto li comprende entrambi.
- **Una regola del preprocessing ne rompeva un'altra.** Quella delle parole in maiuscolo scattava
  dentro il token `<IRONY>` appena inserito (`<IRONY <ALTERNATE>>`). Qui è corretta.
- **La soglia può falsare il confronto.** Sull'ironia l'LLM è quasi sempre sicurissimo: la soglia
  migliore è oltre 0,999. Una prima versione di questo progetto provava soglie solo fino a 0,95, e il
  RAG sembrava fermo a 0,539 invece di 0,704. Ora le soglie seguono la distribuzione di ogni sistema.
- **Train ripulito.** Tolte 3 righe che ne contenevano altre, i doppioni e i tweet presenti anche in
  validazione o test.

## Usarla sul proprio computer

Serve una GPU NVIDIA. Con meno di 10 GB di memoria video l'LLM viene caricato a 4 bit: è stato
provato su una RTX 3050 da 4 GB.

```
git clone https://github.com/GiuseppeGiuliani19/customer-feedback-analyzer
cd customer-feedback-analyzer
pip install -e ".[demo]"
python app.py
```

Al primo avvio l'app scarica i dati, i
[classificatori già addestrati](https://huggingface.co/Giuseppe22/customer-feedback-analyzer) (0,7 GB) e l'LLM
(circa 8 GB), poi costruisce gli indici. Su Windows installa prima
[PyTorch con CUDA](https://pytorch.org/get-started/locally/), perché `pip` da solo prende la
versione senza GPU. Se installi tutto in un ambiente chiamato `.venv`, dentro la cartella del
progetto, poi basta un doppio clic su `Avvia Customer Feedback Analyzer.cmd`.

Per rifare tutto da zero:

```
irorag prepare                  # dati e indici
irorag train --base roberta     # poi deberta e twitter
irorag score-classifiers
irorag score-llm
irorag report                   # sceglie sulla validazione e scrive results/report.md
irorag field-test               # prova sui tweet delle compagnie aeree
```

Per i test: `pip install -e ".[demo,dev]"` e poi `pytest`.

## Struttura

| File | Contenuto |
|---|---|
| `app.py` | L'app web |
| `src/irorag/reader.py`, `triage.py` | Dai modelli al segnale per ogni commento |
| `src/irorag/comments.py` | Controllo dei testi e dei CSV in ingresso |
| `src/irorag/data.py`, `index.py` | Dati ripuliti, embedding, indice FAISS |
| `src/irorag/prompts.py`, `llm.py`, `pipeline.py` | Il RAG |
| `src/irorag/classifier.py` | I classificatori dei notebook, con tre modelli di partenza |
| `src/irorag/experiments.py`, `decision.py`, `metrics.py` | Confronto e scelte |
| `deploy/` | Pubblicazione su Hugging Face |

## Limiti

- **Solo inglese**, e l'addestramento è su tweet: recensioni lunghe o formali sono un'altra cosa.
- **Non c'è un'emozione "neutra"** nei dati: una semplice domanda può finire tra i positivi o i negativi.
- **Un solo addestramento per modello.** Gli intervalli misurano l'incertezza del test, non quanto
  cambierebbe il risultato riaddestrando con un altro seme.
- **Il secondo parere sull'ironia dipende da come è caricato l'LLM.** La sua soglia è misurata a 4
  bit; con il modello intero può cambiare qualche risposta. Il segnale principale non ne risente.
- **L'LLM potrebbe aver già visto TweetEval** durante il suo addestramento: non si può escludere.
- È un aiuto per decidere cosa leggere prima, non un giudizio sulle persone.

## Dati e modelli

I tweet non sono inclusi: il codice li scarica dalle fonti, a versioni fissate.
[TweetEval](https://github.com/cardiffnlp/tweeteval) per addestramento e valutazione,
[Twitter US Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment)
(CC BY-NC-SA 4.0) solo per la prova sui clienti. Modelli:
[Qwen3-4B-Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
[bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5),
[twitter-roberta-base](https://huggingface.co/cardiffnlp/twitter-roberta-base-2022-154m),
[roberta-base](https://huggingface.co/FacebookAI/roberta-base),
[DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-base).
