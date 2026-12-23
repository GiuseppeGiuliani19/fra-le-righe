import csv

import numpy as np

from irorag import fieldtest
from irorag.triage import MISLEADING, NEGATIVE, read

ANGER, JOY = [0.9, 0.05, 0.03, 0.02], [0.05, 0.9, 0.03, 0.02]


def test_load_keeps_unique_tweets_everyone_agreed_on(tmp_path):
    folder = tmp_path / "airline"
    folder.mkdir()
    with (folder / "Tweets.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "airline_sentiment", "airline_sentiment_confidence"])
        writer.writerow(["@air late\nagain", "negative", "1.0"])
        writer.writerow(["@other late again", "negative", "1.0"])
        writer.writerow(["maybe", "neutral", "0.6"])
        writer.writerow(["@air", "neutral", "1.0"])
    assert fieldtest.load_airline(tmp_path) == (["@air late\nagain"], ["negative"])


def test_summary_counts_sentiments_under_each_signal():
    texts = ["a", "b", "c"]
    readings = read(
        texts, np.array([JOY, JOY, ANGER]), np.array([0.9, 0.9, 0.1]), [True, True, None]
    )
    sentiments = dict(zip(texts, ["negative", "positive", "negative"], strict=True))
    counts = fieldtest.summarise(readings, sentiments)
    assert counts[MISLEADING] == {"negative": 1, "neutral": 0, "positive": 1}
    assert counts[NEGATIVE]["negative"] == 1
    assert fieldtest.negative_share(counts[MISLEADING]) == 0.5
