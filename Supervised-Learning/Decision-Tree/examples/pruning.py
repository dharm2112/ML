"""Training-only pruning path; choose from a predeclared alpha grid with CV."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    tree = DecisionTreeClassifier(random_state=42)
    path = tree.cost_complexity_pruning_path(X_train, y_train)
    print("Training-only weakest-link alphas:", path.ccp_alphas)
    print("Training total leaf impurities:", path.impurities)
    # Fixed candidates do not use labels from validation folds to derive alphas.
    candidates = np.r_[0.0, np.logspace(-4, -1, 10)]
    search = GridSearchCV(tree, {"ccp_alpha": candidates}, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro").fit(X_train, y_train)
    print("Selected alpha:", search.best_params_, "CV macro F1:", search.best_score_)
    print("Test accuracy:", search.best_estimator_.score(X_test, y_test), "Leaves:", search.best_estimator_.get_n_leaves())
