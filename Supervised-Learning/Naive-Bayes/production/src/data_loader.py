import csv
from sklearn.model_selection import train_test_split
from .config import ROOT, SEED


def validate(texts):
    if not isinstance(texts, (list, tuple)) or not 1 <= len(texts) <= 1000:
        raise ValueError("Provide a batch of 1 to 1000 messages")
    if any(not isinstance(t, str) or not t.strip() or len(t) > 10000 for t in texts):
        raise ValueError("Each message must contain 1 to 10000 characters and some non-whitespace")
    return [t.strip() for t in texts]


def split(name="spam"):
    labels = {"spam": {"ham", "spam"}, "sentiment": {"negative", "positive"}}
    if name not in labels:
        raise ValueError("Unknown corpus")
    with (ROOT / "datasets" / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    X = validate([r["text"] for r in rows])
    y = [r["label"] for r in rows]
    if set(y) != labels[name] or len(set(t.casefold() for t in X)) != len(X):
        raise ValueError("Check labels and repeated messages")
    return train_test_split(X, y, stratify=y, test_size=0.25, random_state=SEED)
