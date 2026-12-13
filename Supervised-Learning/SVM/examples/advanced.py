"""Kernel maps, validation, mixed features and novelty detection."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris, make_moons
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import RBFSampler, Nystroem
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, OneHotEncoder
from sklearn.svm import LinearSVC, OneClassSVM, SVC


def quadratic(X, Z):
    return (1 + X @ Z.T) ** 2


if __name__ == "__main__":
    X, y = make_moons(n_samples=240, noise=0.2, random_state=42)
    for kernel in ["linear", "poly", "rbf", "sigmoid", quadratic]:
        pipe = make_pipeline(StandardScaler(), SVC(kernel=kernel))
        print(kernel if isinstance(kernel, str) else "custom", cross_val_score(pipe, X, y, cv=4).mean())
    for mapping in [RBFSampler(gamma=1, n_components=100, random_state=42),
                    Nystroem(gamma=1, n_components=40, random_state=42)]:
        pipe = make_pipeline(StandardScaler(), mapping, LinearSVC(dual="auto", random_state=42))
        print(type(mapping).__name__, cross_val_score(pipe, X, y, cv=4).mean())
    X, y = load_iris(return_X_y=True)
    for scaler in [StandardScaler(), MinMaxScaler(), RobustScaler()]:
        for reduce in [PCA(n_components=2), SelectKBest(k=2)]:
            pipe = make_pipeline(scaler, reduce, SVC())
            print(type(scaler).__name__, type(reduce).__name__, cross_val_score(pipe, X, y, cv=4).mean())
    # A toy nominal field demonstrates the preprocessing mechanics.
    rng = np.random.default_rng(42)
    mixed = X.astype(object)
    mixed[:, 3] = rng.choice(["north", "south"], len(X))
    mixed[::12, 0] = np.nan
    mixed[::10, 3] = np.nan
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    category = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    transform = ColumnTransformer([("measure", numeric, [0, 1, 2]), ("site", category, [3])])
    print("Mixed fields", cross_val_score(make_pipeline(transform, SVC()), mixed, y, cv=3).mean())
    normal = rng.normal(size=(200, 2))
    training, held_out = train_test_split(normal, random_state=42)
    novelty = make_pipeline(StandardScaler(), OneClassSVM(nu=0.05)).fit(training)
    print("Normal rejection rate", np.mean(novelty.predict(held_out) == -1))
    print("Distant point flags", novelty.predict([[6, 6], [-6, 4]]))
