---
title: Customer Feedback Analyzer
emoji: 💬
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
short_description: Trova i complimenti ironici tra i commenti dei clienti
datasets:
  - cardiffnlp/tweet_eval
models:
  - Qwen/Qwen3-4B-Instruct-2507
  - BAAI/bge-small-en-v1.5
  - microsoft/deberta-v3-base
preload_from_hub:
  - Qwen/Qwen3-4B-Instruct-2507
  - BAAI/bge-small-en-v1.5
  - microsoft/deberta-v3-base config.json,spm.model,tokenizer_config.json
---

Legge i commenti dei clienti in inglese e segnala quelli che sembrano complimenti ma sono ironici.
Per ogni commento recupera tweet simili già etichettati e un modello linguistico scrive perché.

Codice, misure e limiti: https://github.com/GiuseppeGiuliani19/customer-feedback-analyzer
