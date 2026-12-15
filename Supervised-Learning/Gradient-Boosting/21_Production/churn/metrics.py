import json
import numpy as np
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             log_loss, roc_auc_score)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def report(y, p, threshold=.5):
    truth = np.asarray(y)
    label = (p >= threshold).astype(int)
    return dict(threshold=float(threshold), matrix=confusion_matrix(truth, label, labels=[0, 1]).tolist(),
                report=classification_report(truth, label, output_dict=True, zero_division=0),
                roc_auc=float(roc_auc_score(truth, p)), average_precision=float(average_precision_score(truth, p)),
                log_loss=float(log_loss(truth, p)), error_positions=np.flatnonzero(label != truth).tolist())
