"""Trusted artifact inference with exact local decision-path explanations."""
from time import perf_counter
import joblib
import numpy as np

from .config import MODEL_PATH
from .data_loader import load_dataset, validate_input


def predict(frame, path=MODEL_PATH):
    bundle = joblib.load(path)  # Never deserialize untrusted Joblib artifacts.
    X = validate_input(frame, bundle["schema"])
    start = perf_counter()
    labels = bundle["pipeline"].predict(X)
    return labels, (perf_counter() - start) * 1000


def explain(frame, bundle):
    X = validate_input(frame, bundle["schema"])
    pipeline = bundle["pipeline"]
    # sklearn trees convert dense features to float32 before comparisons.
    transformed = np.asarray(pipeline["preprocess"].transform(X), dtype=np.float32)
    names = pipeline["preprocess"].get_feature_names_out()
    tree = pipeline["tree"].tree_
    explanations = []
    for row in transformed:
        node, rules = 0, []
        while tree.children_left[node] != tree.children_right[node]:
            feature, threshold = tree.feature[node], tree.threshold[node]
            go_left = row[feature] <= threshold
            rules.append({"feature": str(names[feature]), "value": float(row[feature]),
                          "operator": "<=" if go_left else ">", "threshold": float(threshold)})
            node = tree.children_left[node] if go_left else tree.children_right[node]
        explanations.append({"leaf_id": int(node), "rules": rules})
    return explanations


if __name__ == "__main__":
    X, _ = load_dataset("loan", "test")
    print("Labels and batch milliseconds:", predict(X.head()))
    print("First row decision path:", explain(X.head(1), joblib.load(MODEL_PATH)))
