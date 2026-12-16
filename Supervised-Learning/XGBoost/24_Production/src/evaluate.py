import numpy as np
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             precision_recall_curve, average_precision_score, auc, log_loss)


def metrics(y, p, threshold=.5):
    pred = (np.asarray(p) >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(threshold=float(threshold), report=classification_report(y, pred, output_dict=True,
                                                                         zero_division=0),
                confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
                log_loss=float(log_loss(y, p, labels=[0, 1])),
                roc_auc=float(roc_auc_score(y, p)), pr_auc=float(auc(recall, precision)),
                average_precision=float(average_precision_score(y, p)),
                errors=np.flatnonzero(y != pred).tolist())


def profile(X, p):
    return dict(monthly=float((X.contract == "monthly").mean()),
                missing=float(X.isna().to_numpy().mean()), mean_score=float(np.mean(p)),
                positive=float((np.asarray(p) >= .5).mean()))


if __name__ == "__main__":
    from .data_loader import read
    from .predict import load, score
    X, y = read("churn", "test")
    result = score(X, load())
    print(metrics(y, result["probabilities"]), result["drift"])
