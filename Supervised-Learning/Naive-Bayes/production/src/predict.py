from .data_loader import validate
from .utils import load, logger


def predict(texts, bundle):
    X = validate(texts)
    model = bundle["pipeline"]
    counts = model["words"].transform(X)
    probabilities = model["nb"].predict_proba(counts)
    spam = list(model.classes_).index("spam")
    return [dict(label=str(model.classes_[row.argmax()]), spam_probability=float(row[spam]),
                 no_known_terms=bool(size == 0))
            for row, size in zip(probabilities, counts.getnnz(axis=1))]


if __name__ == "__main__":
    logger().info("Predictions %s", predict(["claim a cash prize", "team meeting", "zzunknown"], load()))
