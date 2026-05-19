from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.base import BaseEstimator

RANDOM_STATE = 42


def grid_search(
    model: BaseEstimator,
    param_grid: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = "accuracy",
    n_jobs: int = -1,
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    grid = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=1,
    )
    grid.fit(X, y)
    return grid.best_estimator_, {
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
        "cv_results": grid.cv_results_,
    }


def random_search(
    model: BaseEstimator,
    param_distributions: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    n_iter: int = 100,
    scoring: str = "accuracy",
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    random_search = RandomizedSearchCV(
        model,
        param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=1,
    )
    random_search.fit(X, y)
    return random_search.best_estimator_, {
        "best_params": random_search.best_params_,
        "best_score": random_search.best_score_,
        "cv_results": random_search.cv_results_,
    }


def cross_validate(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = "accuracy",
) -> Dict[str, Any]:
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return {
        "scores": scores.tolist(),
        "mean": scores.mean(),
        "std": scores.std(),
        "cv": cv,
        "scoring": scoring,
    }
