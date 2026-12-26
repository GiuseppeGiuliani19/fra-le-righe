---
language: en
base_model: microsoft/deberta-v3-base
pipeline_tag: text-classification
datasets:
  - cardiffnlp/tweet_eval
tags:
  - irony-detection
  - emotion-recognition
---

# Customer Feedback Analyzer: classificatori di ironia ed emozioni

I due classificatori usati da
[Customer Feedback Analyzer](https://github.com/GiuseppeGiuliani19/customer-feedback-analyzer), un'app che legge i
commenti dei clienti tenendo conto dell'ironia. Codice, confronti e limiti sono su GitHub.

| File | Compito | Classi |
|---|---|---|
| `irony_deberta.safetensors` | Ironia | non ironico, ironico |
| `emotion_deberta.safetensors` | Emozioni | rabbia, gioia, ottimismo, tristezza |

Macro F1 sul test di TweetEval: **0,731** per l'ironia e **0,801** per le emozioni. Per l'ironia il
test è senza `#irony`, `#sarcasm` e `#not`, che regalerebbero la risposta: lasciandoli sarebbe 0,772.

## Come si usano

Non sono modelli `transformers` standard: hanno una testa di classificazione e un preprocessing
propri, quindi `AutoModel.from_pretrained` non basta. Si caricano con il codice del progetto:

```python
from pathlib import Path

from huggingface_hub import hf_hub_download
from irorag.classifier import Classifier
from irorag.tasks import IRONY

path = hf_hub_download("Giuseppe22/customer-feedback-analyzer", "irony_deberta.safetensors")
classifier = Classifier(IRONY, "deberta", Path(path))
classifier.probabilities(["Wow, third delay this week. You guys are really spoiling me"])
```

## Limiti

- Solo tweet in inglese: su altre lingue o su testi lunghi non sono stati misurati.
- Le probabilità non sono calibrate. Per l'ironia va usata la soglia scelta sulla validazione, che
  si trova in `results/selection.json` nel progetto.
- Servono a decidere cosa leggere prima, non a giudicare le persone.

Pesi salvati a 16 bit. Modello di partenza:
[DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base) (licenza MIT). Dati:
[TweetEval](https://github.com/cardiffnlp/tweeteval), non inclusi.
