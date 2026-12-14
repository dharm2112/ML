"""Incremental fitting with a stable, bounded vocabulary representation."""
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.naive_bayes import MultinomialNB


def batches(path, size=8):
    with path.open(encoding="utf-8", newline="") as stream:
        batch = []
        for row in csv.DictReader(stream):
            batch.append(row)
            if len(batch) == size:
                yield batch
                batch = []
        if batch:
            yield batch


if __name__ == "__main__":
    words = HashingVectorizer(n_features=4096, alternate_sign=False, norm=None)
    model = MultinomialNB()
    corpus = Path(__file__).resolve().parents[1] / "datasets/spam.csv"
    for i, batch in enumerate(batches(corpus)):
        X = words.transform(row["text"] for row in batch)
        y = np.array([row["label"] for row in batch])
        model.partial_fit(X, y, classes=["ham", "spam"] if i == 0 else None,
                          sample_weight=np.where(y == "spam", 2., 1.))
        print("Weighted documents", model.class_count_, "priors", np.exp(model.class_log_prior_))
    print(model.classes_, model.predict_proba(words.transform(["free prize"])))
