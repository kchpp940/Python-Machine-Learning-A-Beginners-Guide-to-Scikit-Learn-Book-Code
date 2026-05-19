import numpy as np
from typing import Dict, Any, Optional, Union, List, Tuple, Callable
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from ..config import RANDOM_STATE


def grid_search(
    estimator: Any,
    param_grid: Dict[str, Any],
    X: Union[np.ndarray, "pd.DataFrame"],
    y: Union[np.ndarray, "pd.Series"],
    cv: int = 5,
    scoring: Optional[str] = None,
    n_jobs: int = -1,
    verbose: int = 1,
) -> GridSearchCV:
    search = GridSearchCV(
        estimator,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    search.fit(X, y)
    return search


def random_search(
    estimator: Any,
    param_distributions: Dict[str, Any],
    X: Union[np.ndarray, "pd.DataFrame"],
    y: Union[np.ndarray, "pd.Series"],
    n_iter: int = 100,
    cv: int = 5,
    scoring: Optional[str] = None,
    n_jobs: int = -1,
    random_state: int = RANDOM_STATE,
    verbose: int = 1,
) -> RandomizedSearchCV:
    search = RandomizedSearchCV(
        estimator,
        param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=verbose,
    )
    search.fit(X, y)
    return search


def cross_validate(
    estimator: Any,
    X: Union[np.ndarray, "pd.DataFrame"],
    y: Union[np.ndarray, "pd.Series"],
    cv: int = 5,
    scoring: Optional[str] = None,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    scores = cross_val_score(estimator, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
    return {
        "scores": scores,
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "cv": cv,
    }


def print_search_results(search: Union[GridSearchCV, RandomizedSearchCV], top_n: int = 5) -> None:
    print(f"\n{'='*60}")
    print(f"  Best Parameters: {search.best_params_}")
    print(f"  Best Score: {search.best_score_:.4f}")
    print(f"{'='*60}")
    print(f"\n  Top {top_n} Results:")
    print(f"  {'-'*60}")

    results = search.cv_results_
    for i in range(min(top_n, len(results["params"]))):
        idx = np.argsort(results["rank_test_score"])[i]
        print(f"  Rank {i+1}: Score={results['mean_test_score'][idx]:.4f} (+/-{results['std_test_score'][idx]:.4f})")
        print(f"    Params: {results['params'][idx]}")
    print(f"{'='*60}\n")


def get_optimizer(
    estimator,
    param_grid=None,
    param_distributions=None,
    search_type='grid',
    cv=5,
    scoring=None,
    n_iter=100,
    n_jobs=-1,
    verbose=1,
    random_state=RANDOM_STATE,
):
    if search_type == 'grid':
        if param_grid is None:
            raise ValueError("param_grid is required for grid search")
        return GridSearchCV(
            estimator,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=verbose,
        )
    elif search_type == 'random':
        if param_distributions is None:
            raise ValueError("param_distributions is required for random search")
        return RandomizedSearchCV(
            estimator,
            param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown search_type: {search_type}. Use 'grid' or 'random'.")


__all__ = [
    'grid_search',
    'random_search',
    'cross_validate',
    'print_search_results',
    'get_optimizer',
]
