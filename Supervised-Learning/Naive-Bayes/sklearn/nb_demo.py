"""One example per input representation."""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import (GaussianNB, BernoulliNB, CategoricalNB,
                                 MultinomialNB, ComplementNB)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder


def reserve_unknown(codes):
    return codes + 1  # -1 becomes 0, observed categories start at 1


def customer_model():
    # Two known levels plus a reserved unknown per feature.
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=int)
    model = make_pipeline(encoder, FunctionTransformer(reserve_unknown),
                          CategoricalNB(min_categories=3))
    return model.fit([["web", "new"], ["shop", "new"], ["shop", "returning"],
                      ["web", "returning"], ["web", "new"], ["shop", "returning"]],
                     ["no", "no", "yes", "yes", "no", "yes"])


if __name__ == "__main__":
    X, y = load_iris(return_X_y=True)
    train, test, labels, truth = train_test_split(X, y, stratify=y, random_state=42)
    iris = GaussianNB().fit(train, labels)
    print("Iris accuracy", iris.score(test, truth), "means", iris.theta_, "variances", iris.var_)
    customers = customer_model()
    print("Buy?", customers.classes_, customers.predict_proba([["mobile", "returning"]]))
    for nb in (MultinomialNB(), BernoulliNB(binarize=None), ComplementNB(norm=True)):
        counts = CountVectorizer(binary=isinstance(nb, BernoulliNB))
        model = make_pipeline(counts, nb).fit(
            ["free prize", "free cash", "lunch today", "meeting today", "meeting lunch"],
            ["spam", "spam", "ham", "ham", "ham"])
        print(type(nb).__name__, nb.classes_, model.predict_proba(["free free today"]))
        print(counts.get_feature_names_out(), nb.feature_log_prob_)
