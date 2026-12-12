"""Identical splits/metrics compare five requested baselines with Random Forest."""
from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.ensemble import BaggingClassifier, BaggingRegressor, ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import f1_score, mean_absolute_error


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
    models = {"Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
              "Bagging": BaggingClassifier(n_estimators=40, random_state=42, n_jobs=1),
              "Random Forest": RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=1),
              "Extra Trees": ExtraTreesClassifier(n_estimators=40, random_state=42, n_jobs=1),
              "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier())}
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    for name, model in models.items():
        scores = cross_val_score(model, a, c, scoring="f1_macro", cv=cv)
        model.fit(a, c)
        print(name, "CV F1 mean/std:", scores.mean(), scores.std(), "test macro F1:", f1_score(d, model.predict(b), average="macro"))
    X, y = make_regression(n_samples=200, n_features=4, noise=10, random_state=42)
    a, b, c, d = train_test_split(X, y, random_state=42)
    for cls in [BaggingRegressor, RandomForestRegressor, ExtraTreesRegressor]:
        model = cls(n_estimators=40, random_state=42, n_jobs=1).fit(a, c)
        print(cls.__name__, "Regression MAE:", mean_absolute_error(d, model.predict(b)))
