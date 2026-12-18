"""Real wine data, synthetic boundaries, validation and model interpretation."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine, make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import DecisionBoundaryDisplay, PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, log_loss,
                             make_scorer, fbeta_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT = Path(__file__).resolve().parents[1] / "outputs"


def run():
    X, labels = load_wine(return_X_y=True, as_frame=True)
    y = (labels == 0).astype(int)
    a, b, c, d = train_test_split(X, y, stratify=y, random_state=42)
    cv = StratifiedKFold(3, shuffle=True, random_state=42)
    boost = GradientBoostingClassifier(n_estimators=50, random_state=42)
    models = {"Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
              "Forest": RandomForestClassifier(random_state=42),
              "Logistic": make_pipeline(StandardScaler(), LogisticRegression()),
              "Boost": boost, "Calibrated": CalibratedClassifierCV(boost, cv=cv)}
    result = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for name, model in models.items():
        folds = cross_val_score(model, a, c, cv=cv, scoring=make_scorer(fbeta_score, beta=2))
        model.fit(a, c)
        p = model.predict_proba(b)[:, 1]
        result[name] = dict(cv_f2=folds.tolist(), log_loss=float(log_loss(d, p)),
                            accuracy=float(model.score(b, d)))
        PrecisionRecallDisplay.from_predictions(d, p, ax=axes[0, 0], name=name)
    axes[0, 0].set_title("Wine class 0 vs other cultivars")
    imp = permutation_importance(boost, b, d, scoring="neg_log_loss", n_repeats=5, random_state=42)
    order = np.argsort(imp.importances_mean)[-5:]
    axes[0, 1].barh(X.columns[order], imp.importances_mean[order], xerr=imp.importances_std[order])
    axes[0, 1].set(title="Permutation importance", xlabel="Increase in holdout log loss")
    PartialDependenceDisplay.from_estimator(boost, a, [int(boost.feature_importances_.argmax())],
                                           method="brute", ax=axes[1, 0])
    sizes, fit, val = learning_curve(boost, a, c, cv=cv, scoring="accuracy", shuffle=True,
                                    random_state=42, train_sizes=[.25, .5, .75, 1.])
    for values, name in [(fit, "Training"), (val, "Validation")]:
        axes[1, 1].plot(sizes, values.mean(axis=1), "o-", label=name)
    axes[1, 1].set(title="Learning curve", xlabel="Training rows", ylabel="Accuracy")
    axes[1, 1].legend()
    figures = OUT / "visualizations"
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "interpretation.png", dpi=140)
    (OUT / "wine.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    X, y = make_moons(300, noise=.23, random_state=42)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, stages in zip(axes, [1, 10, 80]):
        model = GradientBoostingClassifier(n_estimators=stages, max_depth=2, random_state=42)
        model.fit(X, y, sample_weight=np.where(y == 1, 1.5, 1.))
        DecisionBoundaryDisplay.from_estimator(model, X, response_method="predict_proba",
                                               ax=ax, cmap="coolwarm", alpha=.65, vmin=0, vmax=1)
        ax.scatter(*X.T, c=y, cmap="coolwarm", s=9, edgecolors="k", linewidths=.3)
        ax.set_title(f"{stages} boosting stages")
    fig.savefig(figures / "boundaries.png", dpi=140)
    print(result)


if __name__ == "__main__":
    run()
