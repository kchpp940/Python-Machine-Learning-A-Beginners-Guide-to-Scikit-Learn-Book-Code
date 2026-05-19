import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, confusion_matrix, classification_report

RANDOM_STATE = 42


def _is_classification(y):
    if hasattr(y, 'dtype'):
        if y.dtype.kind in ('i', 'u'):
            return True
        if y.dtype.kind == 'f':
            unique_vals = np.unique(y)
            return len(unique_vals) <= 10 or np.all(np.equal(np.mod(unique_vals, 1), 0))
    return False


def split_data(X, y, test_size=0.2, task=None, random_state=RANDOM_STATE, **kwargs):
    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    stratify = y if task == "classification" else None

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify, **kwargs
    )


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def evaluate(y_true, y_pred, task=None):
    if task is None:
        task = "classification" if _is_classification(y_true) else "regression"

    if task == "classification":
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        }
    else:
        return {
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred),
        }
