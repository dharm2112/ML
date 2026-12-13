"""Inspect Iris models and compare multiclass scores on one split."""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC, NuSVC


if __name__ == "__main__":
    data = load_iris()
    X, test, y, target = train_test_split(data.data, data.target, stratify=data.target, random_state=42)
    print(data.feature_names, X.shape, data.target_names, "training means", X.mean(axis=0))
    for estimator in [LinearSVC(dual="auto", random_state=42), SVC(kernel="linear"), SVC(), NuSVC(nu=0.3)]:
        model = make_pipeline(StandardScaler(), estimator).fit(X, y)
        print(estimator, "accuracy", model.score(test, target), "predictions", model.predict(test[:2]))
        print("Decision scores", model.decision_function(test[:2]))
        if hasattr(estimator, "support_"):
            print("Support counts", estimator.n_support_, "indices", estimator.support_[:3])
            print("Scaled support vectors", estimator.support_vectors_[:3])
