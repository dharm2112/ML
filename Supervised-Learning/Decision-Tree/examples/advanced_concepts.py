"""Importance, instability, imbalance, ordinal encoding and multi-output trees."""
import numpy as np
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


if __name__ == "__main__":
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
    tree = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
    permutation = permutation_importance(tree, X_test, y_test, scoring="f1_macro", n_repeats=5, random_state=42)
    for index in np.argsort(permutation.importances_mean)[-5:][::-1]:
        print(data.feature_names[index], "impurity importance:", tree.feature_importances_[index],
              "permutation mean/std:", permutation.importances_mean[index], permutation.importances_std[index])
    # Explanation of a frozen model on holdout; do not tune based on these importances.
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X_train), len(X_train), replace=True)
    perturbed = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train[indices], y_train[indices])
    print("Bootstrap disagreement rate:", np.mean(tree.predict(X_test) != perturbed.predict(X_test)))
    X, y = make_classification(n_samples=500, n_features=6, weights=[0.9, 0.1], random_state=42)
    a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
    for weight in [None, "balanced"]:
        model = DecisionTreeClassifier(max_depth=4, class_weight=weight, random_state=42).fit(a, c)
        print("class_weight:", weight, "macro F1:", f1_score(d, model.predict(b), average="macro"))
    encoder = OrdinalEncoder(categories=[["low", "medium", "high"]], handle_unknown="use_encoded_value", unknown_value=-1)
    print("Domain-ordered categories:", encoder.fit_transform([["high"], ["low"], ["medium"]]).ravel())
    t = np.linspace(0, 6, 50)[:, None]
    targets = np.c_[np.sin(t[:, 0]), np.cos(t[:, 0])]
    regressor = DecisionTreeRegressor(max_depth=4, random_state=42).fit(t, targets)
    classifier = DecisionTreeClassifier(max_depth=3, random_state=42).fit(t, (targets > 0).astype(int))
    print("Multi-output regression:", regressor.predict([[1], [4]]))
    print("Multi-output classification:", classifier.predict([[1], [4]]))
    print("Probability shapes by output:", [p.shape for p in classifier.predict_proba([[1], [4]])])
