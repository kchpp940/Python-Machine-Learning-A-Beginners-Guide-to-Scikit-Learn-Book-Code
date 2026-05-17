import numpy as np
from sklearn.model_selection import (
    train_test_split,
    StratifiedShuffleSplit,
    StratifiedKFold,
)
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
            if len(unique_vals) <= 10 and np.all(unique_vals == unique_vals.astype(int)):
                return True
    return False


def split_data(X, y, test_size=0.2, random_state=None, stratify=None, task=None):
    if random_state is None:
        random_state = RANDOM_STATE
    if stratify is None:
        if task == "classification" or (task is None and _is_classification(y)):
            stratify = y
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )


def evaluate_model(y_true, y_pred):
    if _is_classification(y_true):
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(y_true, y_pred),
        }
    else:
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
        }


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


def stratified_shuffle_split(n_splits=5, test_size=0.2, random_state=None):
    if random_state is None:
        random_state = RANDOM_STATE
    return StratifiedShuffleSplit(
        n_splits=n_splits, test_size=test_size, random_state=random_state
    )


def stratified_kfold(n_splits=5, shuffle=True, random_state=None):
    if random_state is None:
        random_state = RANDOM_STATE
    return StratifiedKFold(
        n_splits=n_splits, shuffle=shuffle, random_state=random_state
    )
