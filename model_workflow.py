import numpy as np
import pandas as pd
from typing import Any, Dict, Optional, Tuple, Union
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    cross_validate,
    StratifiedKFold,
    KFold,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_squared_error,
    r2_score,
    mean_absolute_error,
)

RANDOM_STATE = 42


def _is_classification(y: Any) -> bool:
    if hasattr(y, 'dtype'):
        if y.dtype.kind in ('i', 'u'):
            return True
        if y.dtype.kind == 'f':
            unique_vals = np.unique(y)
            return len(unique_vals) < 20 and all(v == int(v) for v in unique_vals)
    if hasattr(y, 'iloc'):
        return _is_classification(y.values)
    return False


def split_data(
    X: Any,
    y: Any,
    test_size: float = 0.2,
    task: Optional[str] = None,
    random_state: int = RANDOM_STATE,
    **kwargs
) -> Tuple[Any, Any, Any, Any]:
    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    split_kwargs = {"test_size": test_size, "random_state": random_state}
    split_kwargs.update(kwargs)

    if task == "classification" and "stratify" not in split_kwargs:
        split_kwargs["stratify"] = y

    return train_test_split(X, y, **split_kwargs)


def train_model(
    model: Any,
    X_train: Any,
    y_train: Any,
    **fit_kwargs
) -> Any:
    model.fit(X_train, y_train, **fit_kwargs)
    return model


def evaluate_classification(
    y_true: Any,
    y_pred: Any,
    y_proba: Optional[Any] = None,
    average: str = "weighted",
) -> Dict[str, Any]:
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }
    return results


def evaluate_regression(
    y_true: Any,
    y_pred: Any,
) -> Dict[str, Any]:
    results = {
        "mse": mean_squared_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }
    return results


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    task: Optional[str] = None,
    return_predictions: bool = False,
    **eval_kwargs
) -> Dict[str, Any]:
    if task is None:
        task = "classification" if _is_classification(y_test) else "regression"

    y_pred = model.predict(X_test)
    y_proba = None
    if task == "classification" and hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)

    if task == "classification":
        metrics = evaluate_classification(y_test, y_pred, y_proba, **eval_kwargs)
    else:
        metrics = evaluate_regression(y_test, y_pred)

    if hasattr(model, "score"):
        try:
            metrics["model_score"] = model.score(X_test, y_test)
        except Exception:
            pass

    if return_predictions:
        metrics["y_pred"] = y_pred
        if y_proba is not None:
            metrics["y_proba"] = y_proba

    return metrics


def display_results(
    metrics: Dict[str, Any],
    task: str,
    model_name: Optional[str] = None,
    indent: int = 0,
) -> None:
    prefix = "  " * indent
    if model_name:
        print(f"{prefix}=== {model_name} Results ({task.capitalize()}) ===")
    else:
        print(f"{prefix}=== {task.capitalize()} Results ===")

    if task == "classification":
        print(f"{prefix}Accuracy:  {metrics.get('accuracy', 'N/A'):.4f}")
        print(f"{prefix}Precision: {metrics.get('precision', 'N/A'):.4f}")
        print(f"{prefix}Recall:    {metrics.get('recall', 'N/A'):.4f}")
        print(f"{prefix}F1 Score:  {metrics.get('f1', 'N/A'):.4f}")
        if "model_score" in metrics:
            print(f"{prefix}Model Score: {metrics['model_score']:.4f}")
        if "confusion_matrix" in metrics:
            print(f"{prefix}Confusion Matrix:")
            cm = metrics["confusion_matrix"]
            for row in cm:
                print(f"{prefix}  {row}")
    else:
        print(f"{prefix}MSE:       {metrics.get('mse', 'N/A'):.4f}")
        print(f"{prefix}RMSE:      {metrics.get('rmse', 'N/A'):.4f}")
        print(f"{prefix}MAE:       {metrics.get('mae', 'N/A'):.4f}")
        print(f"{prefix}R2 Score:  {metrics.get('r2', 'N/A'):.4f}")
        if "model_score" in metrics:
            print(f"{prefix}Model Score: {metrics['model_score']:.4f}")


def model_workflow(
    model: Any,
    X: Any,
    y: Any,
    task: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    model_name: Optional[str] = None,
    display: bool = True,
    return_predictions: bool = False,
    **kwargs
) -> Dict[str, Any]:
    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    if model_name is None:
        model_name = type(model).__name__

    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, task=task, random_state=random_state
    )

    model = train_model(model, X_train, y_train)

    metrics = evaluate_model(
        model, X_test, y_test, task=task, return_predictions=return_predictions
    )

    metrics["X_train_shape"] = X_train.shape
    metrics["X_test_shape"] = X_test.shape
    metrics["task"] = task
    metrics["model_name"] = model_name
    metrics["model"] = model
    metrics["X_train"] = X_train
    metrics["X_test"] = X_test
    metrics["y_train"] = y_train
    metrics["y_test"] = y_test

    if display:
        display_results(metrics, task, model_name)

    return metrics


def cross_validation(
    model: Any,
    X: Any,
    y: Any,
    task: Optional[str] = None,
    cv: int = 5,
    scoring: Optional[Union[str, list]] = None,
    random_state: int = RANDOM_STATE,
    display: bool = True,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    if model_name is None:
        model_name = type(model).__name__

    if scoring is None:
        scoring = ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"] if task == "classification" else ["neg_mean_squared_error", "r2", "neg_mean_absolute_error"]

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)

    results = cross_validate(model, X, y, cv=cv_splitter, scoring=scoring, return_train_score=False)

    summary = {}
    for key in results:
        if key.startswith("test_"):
            metric_name = key.replace("test_", "")
            values = results[key]
            summary[metric_name] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "values": values,
            }

    if display:
        print(f"=== {model_name} Cross-Validation Results ({cv}-fold) ===")
        for metric_name, stats in summary.items():
            print(f"  {metric_name:25s}: {stats['mean']:.4f} ± {stats['std']:.4f}")

    return {
        "task": task,
        "model_name": model_name,
        "cv": cv,
        "summary": summary,
        "raw_results": results,
    }


def grid_search(
    model: Any,
    X: Any,
    y: Any,
    param_grid: Dict[str, Any],
    task: Optional[str] = None,
    cv: int = 5,
    scoring: Optional[str] = None,
    random_state: int = RANDOM_STATE,
    display: bool = True,
    model_name: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    if model_name is None:
        model_name = type(model).__name__

    if scoring is None:
        scoring = "accuracy" if task == "classification" else "neg_mean_squared_error"

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)

    search = GridSearchCV(model, param_grid, cv=cv_splitter, scoring=scoring, **kwargs)
    search.fit(X, y)

    result = {
        "task": task,
        "model_name": model_name,
        "best_params": search.best_params_,
        "best_score": search.best_score_,
        "best_estimator": search.best_estimator_,
        "cv_results": search.cv_results_,
        "search": search,
    }

    if display:
        print(f"=== {model_name} Grid Search Results ===")
        print(f"  Best Score: {search.best_score_:.4f}")
        print(f"  Best Params: {search.best_params_}")

    return result


def random_search(
    model: Any,
    X: Any,
    y: Any,
    param_distributions: Dict[str, Any],
    task: Optional[str] = None,
    cv: int = 5,
    n_iter: int = 100,
    scoring: Optional[str] = None,
    random_state: int = RANDOM_STATE,
    display: bool = True,
    model_name: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    if model_name is None:
        model_name = type(model).__name__

    if scoring is None:
        scoring = "accuracy" if task == "classification" else "neg_mean_squared_error"

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(model, param_distributions, n_iter=n_iter, cv=cv_splitter, scoring=scoring, random_state=random_state, **kwargs)
    search.fit(X, y)

    result = {
        "task": task,
        "model_name": model_name,
        "best_params": search.best_params_,
        "best_score": search.best_score_,
        "best_estimator": search.best_estimator_,
        "cv_results": search.cv_results_,
        "search": search,
    }

    if display:
        print(f"=== {model_name} Random Search Results ===")
        print(f"  Best Score: {search.best_score_:.4f}")
        print(f"  Best Params: {search.best_params_}")

    return result


def evaluate_search_results(
    search_result: Dict[str, Any],
    X_test: Any,
    y_test: Any,
    display: bool = True,
) -> Dict[str, Any]:
    best_model = search_result["best_estimator"]
    task = search_result["task"]
    model_name = search_result["model_name"]

    metrics = evaluate_model(best_model, X_test, y_test, task=task, return_predictions=False)

    if display:
        print(f"\n=== {model_name} Test Set Evaluation (Best Model) ===")
        display_results(metrics, task, model_name=None, indent=1)

    return {
        **metrics,
        "best_params": search_result["best_params"],
        "best_cv_score": search_result["best_score"],
        "model": best_model,
    }


def bayesian_search(
    model_factory: Any,
    pbounds: Dict[str, Tuple[float, float]],
    X: Any,
    y: Any,
    task: Optional[str] = None,
    cv: int = 5,
    init_points: int = 5,
    n_iter: int = 10,
    random_state: int = RANDOM_STATE,
    display: bool = True,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    if model_name is None:
        model_name = "Bayesian Optimization Model"

    try:
        from bayes_opt import BayesianOptimization
    except ImportError:
        if display:
            print("bayes_opt package not installed. Install with: pip install bayesian-optimization")
        return {
            "task": task,
            "model_name": model_name,
            "best_params": None,
            "best_score": None,
            "best_estimator": None,
            "search": None,
            "error": "bayes_opt not installed",
        }

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)

    def objective(**params):
        model = model_factory(**params)
        scores = cross_val_score(model, X, y, cv=cv_splitter, scoring="accuracy" if task == "classification" else "neg_mean_squared_error")
        return scores.mean()

    optimizer = BayesianOptimization(f=objective, pbounds=pbounds, random_state=random_state, verbose=0)
    optimizer.maximize(init_points=init_points, n_iter=n_iter)

    best_params = optimizer.max["params"]
    best_score = optimizer.max["target"]
    best_estimator = model_factory(**best_params)
    best_estimator.fit(X, y)

    result = {
        "task": task,
        "model_name": model_name,
        "best_params": best_params,
        "best_score": best_score,
        "best_estimator": best_estimator,
        "search": optimizer,
    }

    if display:
        print(f"=== {model_name} Bayesian Optimization Results ===")
        print(f"  Best Score: {best_score:.4f}")
        print(f"  Best Params: {best_params}")

    return result


def learning_curve(
    model: Any,
    X: Any,
    y: Any,
    task: Optional[str] = None,
    cv: int = 5,
    train_sizes: Optional[np.ndarray] = None,
    scoring: Optional[str] = None,
    random_state: int = RANDOM_STATE,
    display: bool = True,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    from sklearn.model_selection import learning_curve as sk_learning_curve

    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    if model_name is None:
        model_name = type(model).__name__

    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 5)

    if scoring is None:
        scoring = "accuracy" if task == "classification" else "neg_mean_squared_error"

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)

    train_sizes, train_scores, test_scores = sk_learning_curve(
        model, X, y, cv=cv_splitter, train_sizes=train_sizes, scoring=scoring, n_jobs=-1
    )

    result = {
        "task": task,
        "model_name": model_name,
        "train_sizes": train_sizes,
        "train_scores": train_scores,
        "test_scores": test_scores,
        "train_mean": np.mean(train_scores, axis=1),
        "train_std": np.std(train_scores, axis=1),
        "test_mean": np.mean(test_scores, axis=1),
        "test_std": np.std(test_scores, axis=1),
    }

    if display:
        print(f"=== {model_name} Learning Curve ===")
        print(f"  Train sizes: {train_sizes}")
        print(f"  Train scores (mean±std): {result['train_mean']} ± {result['train_std']}")
        print(f"  Test scores (mean±std): {result['test_mean']} ± {result['test_std']}")

    return result


def validation_curve(
    model: Any,
    X: Any,
    y: Any,
    param_name: str,
    param_range: np.ndarray,
    task: Optional[str] = None,
    cv: int = 5,
    scoring: Optional[str] = None,
    random_state: int = RANDOM_STATE,
    display: bool = True,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    from sklearn.model_selection import validation_curve as sk_validation_curve

    if task is None:
        task = "classification" if _is_classification(y) else "regression"

    if model_name is None:
        model_name = type(model).__name__

    if scoring is None:
        scoring = "accuracy" if task == "classification" else "neg_mean_squared_error"

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) if task == "classification" else KFold(n_splits=cv, shuffle=True, random_state=random_state)

    train_scores, test_scores = sk_validation_curve(
        model, X, y, param_name=param_name, param_range=param_range,
        cv=cv_splitter, scoring=scoring, n_jobs=-1
    )

    result = {
        "task": task,
        "model_name": model_name,
        "param_name": param_name,
        "param_range": param_range,
        "train_scores": train_scores,
        "test_scores": test_scores,
        "train_mean": np.mean(train_scores, axis=1),
        "train_std": np.std(train_scores, axis=1),
        "test_mean": np.mean(test_scores, axis=1),
        "test_std": np.std(test_scores, axis=1),
    }

    if display:
        print(f"=== {model_name} Validation Curve (param: {param_name}) ===")
        print(f"  Param range: {param_range}")
        print(f"  Train scores (mean±std): {result['train_mean']} ± {result['train_std']}")
        print(f"  Test scores (mean±std): {result['test_mean']} ± {result['test_std']}")

    return result
