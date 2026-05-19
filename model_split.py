import numpy as np
from sklearn.model_selection import (
    train_test_split,
    StratifiedShuffleSplit,
    StratifiedKFold,
    cross_val_score,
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
from model_workflow import (
    _is_classification,
    split_data as wf_split_data,
    cross_validation as wf_cross_validation,
    grid_search as wf_grid_search,
    random_search as wf_random_search,
    evaluate_search_results as wf_evaluate_search_results,
    bayesian_search as wf_bayesian_search,
    learning_curve as wf_learning_curve,
    validation_curve as wf_validation_curve,
)

RANDOM_STATE = 42


def split_data(
    X,
    y,
    test_size=0.2,
    task=None,
    random_state=RANDOM_STATE,
    **kwargs
):
    return wf_split_data(X, y, test_size=test_size, task=task,
                         random_state=random_state, **kwargs)


def stratified_shuffle_split(n_splits=5, test_size=0.2, random_state=RANDOM_STATE):
    return StratifiedShuffleSplit(
        n_splits=n_splits,
        test_size=test_size,
        random_state=random_state
    )


def stratified_kfold(n_splits=5, shuffle=True, random_state=RANDOM_STATE):
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state
    )


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def precision(y_true, y_pred, average="weighted", zero_division=0):
    return precision_score(y_true, y_pred, average=average, zero_division=zero_division)


def recall(y_true, y_pred, average="weighted", zero_division=0):
    return recall_score(y_true, y_pred, average=average, zero_division=zero_division)


def f1(y_true, y_pred, average="weighted", zero_division=0):
    return f1_score(y_true, y_pred, average=average, zero_division=zero_division)


def mse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def r2(y_true, y_pred):
    return r2_score(y_true, y_pred)


def cross_validation(
    model,
    X,
    y,
    task=None,
    cv=5,
    scoring=None,
    random_state=RANDOM_STATE,
    display=True,
    model_name=None,
):
    return wf_cross_validation(model, X, y, task=task, cv=cv, scoring=scoring,
                                random_state=random_state, display=display,
                                model_name=model_name)


def grid_search(
    model,
    X,
    y,
    param_grid,
    task=None,
    cv=5,
    scoring=None,
    random_state=RANDOM_STATE,
    display=True,
    model_name=None,
    **kwargs
):
    return wf_grid_search(model, X, y, param_grid, task=task, cv=cv, scoring=scoring,
                          random_state=random_state, display=display,
                          model_name=model_name, **kwargs)


def random_search(
    model,
    X,
    y,
    param_distributions,
    task=None,
    cv=5,
    n_iter=100,
    scoring=None,
    random_state=RANDOM_STATE,
    display=True,
    model_name=None,
    **kwargs
):
    return wf_random_search(model, X, y, param_distributions, task=task, cv=cv,
                            n_iter=n_iter, scoring=scoring, random_state=random_state,
                            display=display, model_name=model_name, **kwargs)


def evaluate_search_results(
    search_result,
    X_test,
    y_test,
    display=True,
):
    return wf_evaluate_search_results(search_result, X_test, y_test, display=display)


def bayesian_search(
    model_factory,
    pbounds,
    X,
    y,
    task=None,
    cv=5,
    init_points=5,
    n_iter=10,
    random_state=RANDOM_STATE,
    display=True,
    model_name=None,
):
    return wf_bayesian_search(model_factory, pbounds, X, y, task=task, cv=cv,
                               init_points=init_points, n_iter=n_iter,
                               random_state=random_state, display=display,
                               model_name=model_name)


def learning_curve(
    model,
    X,
    y,
    task=None,
    cv=5,
    train_sizes=None,
    scoring=None,
    random_state=RANDOM_STATE,
    display=True,
    model_name=None,
):
    return wf_learning_curve(model, X, y, task=task, cv=cv, train_sizes=train_sizes,
                             scoring=scoring, random_state=random_state, display=display,
                             model_name=model_name)


def validation_curve(
    model,
    X,
    y,
    param_name,
    param_range,
    task=None,
    cv=5,
    scoring=None,
    random_state=RANDOM_STATE,
    display=True,
    model_name=None,
):
    return wf_validation_curve(model, X, y, param_name, param_range, task=task, cv=cv,
                               scoring=scoring, random_state=random_state, display=display,
                               model_name=model_name)
