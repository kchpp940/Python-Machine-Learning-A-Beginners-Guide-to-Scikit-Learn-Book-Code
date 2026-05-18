import numpy as np
from sklearn.model_selection import (
    train_test_split,
    StratifiedShuffleSplit,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
)

RANDOM_STATE = 42


def _is_classification(y):
    if hasattr(y, 'dtype'):
        if y.dtype.kind in ('i', 'u'):
            return True
        if y.dtype.kind == 'f':
            vals = np.unique(y)
            return len(vals) < 20 and all(float(v).is_integer() for v in vals)
    return False


def split_data(X, y, test_size=0.2, task=None, random_state=RANDOM_STATE):
    if task is None:
        task = "classification" if _is_classification(y) else "regression"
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


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def precision(y_true, y_pred, average='macro', zero_division=0):
    return precision_score(y_true, y_pred, average=average, zero_division=zero_division)


def recall(y_true, y_pred, average='macro', zero_division=0):
    return recall_score(y_true, y_pred, average=average, zero_division=zero_division)


def f1(y_true, y_pred, average='macro', zero_division=0):
    return f1_score(y_true, y_pred, average=average, zero_division=zero_division)


def mse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred)


def cross_validation(estimator, X, y, task=None, cv=5):
    if task is None:
        task = "classification" if _is_classification(y) else "regression"
    scoring = "accuracy" if task == "classification" else "neg_mean_squared_error"
    return cross_val_score(estimator, X, y, cv=cv, scoring=scoring)


def learning_curve_data(estimator, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 5), random_state=RANDOM_STATE):
    return learning_curve(estimator, X, y, cv=cv, train_sizes=train_sizes, random_state=random_state)


def grid_search(estimator, param_grid, X, y, task=None, cv=5):
    from model_optimizer import get_optimizer
    return get_optimizer(task, y).grid_search(estimator, param_grid, X, y, cv=cv)


def random_search(estimator, param_dist, X, y, task=None, cv=5, n_iter=10, random_state=RANDOM_STATE):
    from model_optimizer import get_optimizer
    return get_optimizer(task, y).random_search(
        estimator, param_dist, X, y, cv=cv, n_iter=n_iter, random_state=random_state
    )
