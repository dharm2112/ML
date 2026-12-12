"""Ten offline projects, with training-only search and a fraud threshold example."""
from pathlib import Path
import sys
import json
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, log_loss
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, KFold, cross_val_predict, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "production"))
from src.config import SCHEMAS
from src.data_loader import load_dataset
from src.preprocessing import build_pipeline
from src.evaluate import classification_metrics


def main():
    results = {}
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    for name, data in [("iris", load_iris()), ("breast_cancer", load_breast_cancer())]:
        a, b, c, d = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
        grid = {"max_depth": [4, None], "min_samples_leaf": [1, 4]}
        search = GridSearchCV(RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=1), grid, cv=cv, scoring="f1_macro").fit(a, c)
        predicted, proba = search.predict(b), search.predict_proba(b)
        results[name] = {"accuracy": accuracy_score(d, predicted), "f1_macro": f1_score(d, predicted, average="macro"),
                         "roc_auc": roc_auc_score(d, proba[:, 1]) if len(data.target_names) == 2 else roc_auc_score(d, proba, multi_class="ovr"), "log_loss": log_loss(d, proba)}
        print(name, search.best_params_, classification_report(d, predicted, zero_division=0))
        if name == "iris":
            random_search = RandomizedSearchCV(RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=1),
                      {"max_depth": [2, 4, 8, None], "max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [1, 3, 6]},
                      n_iter=6, cv=cv, scoring="f1_macro", random_state=42).fit(a, c)
            print("Randomized search CV F1:", random_search.best_score_, random_search.best_params_)
    for name, schema in SCHEMAS.items():
        X, y = load_dataset(name)
        test, target = load_dataset(name, "test")
        model = build_pipeline(schema)
        if name == "fraud":
            model.set_params(forest__class_weight="balanced", forest__min_samples_leaf=3)
            # OOF probabilities choose a threshold without reading held-out labels.
            oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            thresholds = np.linspace(0.1, 0.8, 15)
            threshold = float(max(thresholds, key=lambda t: f1_score(y, oof >= t, zero_division=0)))
            model.fit(X, y)
            proba = model.predict_proba(test)
            predicted = (proba[:, 1] >= threshold).astype(int)
            results[name] = dict(classification_metrics(target, predicted, proba), threshold=threshold,
                                 minority_f1=float(f1_score(target, predicted, zero_division=0)))
        else:
            classifier = schema["task"] == "classification"
            search = GridSearchCV(model, {"forest__max_depth": [4, None], "forest__min_samples_leaf": [2, 5]},
                        cv=cv if classifier else KFold(3, shuffle=True, random_state=42),
                        scoring="f1_macro" if classifier else "neg_mean_absolute_error", error_score="raise").fit(X, y)
            predicted = search.predict(test)
            if classifier:
                results[name] = classification_metrics(target, predicted, search.predict_proba(test))
            else:
                mse = mean_squared_error(target, predicted)
                results[name] = {"mae": mean_absolute_error(target, predicted), "mse": mse, "rmse": float(np.sqrt(mse)), "r2": r2_score(target, predicted)}
        print(name, results[name])
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "project_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Completed", len(results), "projects")


if __name__ == "__main__":
    main()
