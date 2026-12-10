"""Train-only feature selection and a small exact-search timing comparison."""
from time import perf_counter
import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


if __name__ == "__main__":
    X, y = make_classification(n_samples=400, n_features=30, n_informative=5, weights=[0.85, 0.15], random_state=42)
    X[::20, 0] = np.nan
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SelectKBest(f_classif, k=5), KNeighborsClassifier(weights="distance"))
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    print("Imbalanced data macro F1:", cross_val_score(pipeline, X, y, scoring="f1_macro", cv=cv).mean())
    rng = np.random.default_rng(42)
    for dimensions in [2, 30, 100]:
        points = rng.normal(size=(1000, dimensions))
        queries = rng.normal(size=(30, dimensions))
        d = np.linalg.norm(points - queries[0], axis=1)
        print("Dimensions:", dimensions, "nearest/farthest ratio:", d.min() / d.max())
        for algorithm in ["brute", "kd_tree", "ball_tree"]:
            start = perf_counter()
            model = NearestNeighbors(n_neighbors=5, algorithm=algorithm).fit(points)
            fit_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            model.kneighbors(queries)
            print(algorithm, "fit ms:", fit_ms, "query batch ms:", (perf_counter() - start) * 1000)
