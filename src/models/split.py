import numpy as np
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    StratifiedShuffleSplit,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    confusion_matrix,
    classification_report,
)

from src.config import RANDOM_STATE


def _is_classification(y):
    if hasattr(y, 'dtype'):
        if y.dtype.kind in ('i', 'u'):
            return True
        if y.dtype.kind == 'f':
            unique_vals = np.unique(y)
            if len(unique_vals) <= 20:
                return True
    return False


def split_data(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=None):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )


def cross_validation(model, X, y, cv=5, scoring=None):
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return {
        'scores': scores,
        'mean': np.mean(scores),
        'std': np.std(scores),
        'cv': cv,
    }


def accuracy(y_true, y_pred):
    return float(accuracy_score(y_true, y_pred))


def mse(y_true, y_pred):
    return float(mean_squared_error(y_true, y_pred))


def precision(y_true, y_pred, average='weighted'):
    return float(precision_score(y_true, y_pred, average=average, zero_division=0))


def recall(y_true, y_pred, average='weighted'):
    return float(recall_score(y_true, y_pred, average=average, zero_division=0))


def f(y_true, y_pred, average='weighted'):
    return float(f1_score(y_true, y_pred, average=average, zero_division=0))


def learning_curve_data(model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 5)):
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes
    )
    return {
        'train_sizes': train_sizes,
        'train_scores': train_scores,
        'test_scores': test_scores,
        'train_scores_mean': np.mean(train_scores, axis=1),
        'train_scores_std': np.std(train_scores, axis=1),
        'test_scores_mean': np.mean(test_scores, axis=1),
        'test_scores_std': np.std(test_scores, axis=1),
    }


def stratified_kfold(n_splits=5, shuffle=True, random_state=RANDOM_STATE):
    return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)


def stratified_shuffle_split(n_splits=10, test_size=0.2, random_state=RANDOM_STATE):
    return StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)


__all__ = [
    'RANDOM_STATE',
    'split_data',
    'cross_validation',
    'accuracy',
    'mse',
    'precision',
    'recall',
    'f',
    'learning_curve_data',
    'stratified_kfold',
    'stratified_shuffle_split',
]
