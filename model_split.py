import numpy as np
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, StratifiedShuffleSplit,
    GridSearchCV, RandomizedSearchCV, cross_val_score, learning_curve
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error, confusion_matrix, classification_report
)

RANDOM_STATE = 42
SCORING_CLASSIFICATION = 'accuracy'
SCORING_REGRESSION = 'r2'


def split_data(X, y, test_size=0.2, random_state=RANDOM_STATE, task=None):
    if task not in ('classification', 'regression'):
        raise ValueError("task must be 'classification' or 'regression'")
    stratify = y if task == 'classification' else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


def stratified_kfold(n_splits=5, shuffle=True, random_state=RANDOM_STATE):
    return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)


def stratified_shuffle_split(n_splits=5, test_size=0.2, random_state=RANDOM_STATE):
    return StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def precision(y_true, y_pred, average='macro', zero_division=0):
    return precision_score(y_true, y_pred, average=average, zero_division=zero_division)


def recall(y_true, y_pred, average='macro', zero_division=0):
    return recall_score(y_true, y_pred, average=average, zero_division=zero_division)


def f1(y_true, y_pred, average='macro', zero_division=0):
    return f1_score(y_true, y_pred, average=average, zero_division=zero_division)


def r2(y_true, y_pred):
    return r2_score(y_true, y_pred)


def mse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred)


def conf_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def class_report(y_true, y_pred):
    return classification_report(y_true, y_pred)


def evaluate_classification(y_true, y_pred):
    return {
        'accuracy': accuracy(y_true, y_pred),
        'precision': precision(y_true, y_pred),
        'recall': recall(y_true, y_pred),
        'f1': f1(y_true, y_pred),
        'confusion_matrix': conf_matrix(y_true, y_pred)
    }


def evaluate_regression(y_true, y_pred):
    return {
        'r2': r2(y_true, y_pred),
        'mse': mse(y_true, y_pred)
    }


def _get_cv(cv, task):
    if cv is None:
        return stratified_kfold() if task == 'classification' else 5
    return cv


def _get_scoring(scoring, task):
    if scoring is not None:
        return scoring
    return SCORING_CLASSIFICATION if task == 'classification' else SCORING_REGRESSION


def grid_search(estimator, param_grid, X, y, task, cv=None, scoring=None, n_jobs=-1, **kwargs):
    cv = _get_cv(cv, task)
    scoring = _get_scoring(scoring, task)
    gs = GridSearchCV(estimator, param_grid, cv=cv, scoring=scoring, n_jobs=n_jobs, **kwargs)
    gs.fit(X, y)
    return gs


def random_search(estimator, param_distributions, X, y, task, n_iter=50, cv=None, scoring=None, n_jobs=-1, random_state=RANDOM_STATE, **kwargs):
    cv = _get_cv(cv, task)
    scoring = _get_scoring(scoring, task)
    rs = RandomizedSearchCV(estimator, param_distributions=param_distributions, n_iter=n_iter, cv=cv, scoring=scoring, n_jobs=n_jobs, random_state=random_state, **kwargs)
    rs.fit(X, y)
    return rs


def cross_validation(estimator, X, y, task, cv=None, scoring=None, **kwargs):
    cv = _get_cv(cv, task)
    scoring = _get_scoring(scoring, task)
    return cross_val_score(estimator, X, y, cv=cv, scoring=scoring, **kwargs)


def learning_curve_data(estimator, X, y, task, cv=None, scoring=None, train_sizes=None, n_jobs=-1, **kwargs):
    cv = _get_cv(cv, task)
    scoring = _get_scoring(scoring, task)
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 5)
    return learning_curve(estimator, X, y, cv=cv, scoring=scoring, train_sizes=train_sizes, n_jobs=n_jobs, **kwargs)
