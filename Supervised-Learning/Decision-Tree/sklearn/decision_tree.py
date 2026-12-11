"""Iris API tour with a readable complete depth-limited tree."""
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


def main():
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
    tree = DecisionTreeClassifier(criterion="gini", splitter="best", max_depth=3,
                                  min_samples_split=2, min_samples_leaf=2,
                                  max_features=None, ccp_alpha=0.0, random_state=42).fit(X_train, y_train)
    print("Predictions:", tree.predict(X_test[:3]))
    print("Class order:", tree.classes_, "Probabilities:", tree.predict_proba(X_test[:3]))
    print("Accuracy:", tree.score(X_test, y_test))
    print("Depth/leaves:", tree.get_depth(), tree.get_n_leaves())
    print("Impurity importances:", dict(zip(data.feature_names, tree.feature_importances_)))
    text = export_text(tree, feature_names=list(data.feature_names))
    print(text)
    output = Path(__file__).resolve().parents[1] / "outputs"
    output.mkdir(exist_ok=True)
    (output / "iris_tree.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
