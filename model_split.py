import numpy as np
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)

RANDOM_STATE = 42


def _is_classification(y):
    if hasattr(y, 'dtype'):
        if y.dtype.kind in ('i', 'u'):
            return True
        if y.dtype.kind == 'f':
            unique_vals = np.unique(y)
            if len(unique_vals) <= 20:
                return True
    return False


def mse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred)


def r2(y_true, y_pred):
    return r2_score(y_true, y_pred)


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def precision(y_true, y_pred, **kwargs):
    return precision_score(y_true, y_pred, **kwargs)


def recall(y_true, y_pred, **kwargs):
    return recall_score(y_true, y_pred, **kwargs)


def f1(y_true, y_pred, **kwargs):
    return f1_score(y_true, y_pred, **kwargs)


def split_data(X, y, test_size=0.2, task="classification", random_state=RANDOM_STATE):
    stratify = y if task == "classification" else None
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )


def stratified_shuffle_split(n_splits=5, test_size=0.2, random_state=RANDOM_STATE):
    return StratifiedShuffleSplit(
        n_splits=n_splits, test_size=test_size, random_state=random_state
    )


def stratified_kfold(n_splits=5, shuffle=True, random_state=RANDOM_STATE):
    return StratifiedKFold(
        n_splits=n_splits, shuffle=shuffle, random_state=random_state
    )


def evaluate_model(y_true, y_pred, task="classification"):
    if task == "classification":
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(y_true, y_pred, output_dict=True),
        }
    else:
        return {
            "mse": mean_squared_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }
