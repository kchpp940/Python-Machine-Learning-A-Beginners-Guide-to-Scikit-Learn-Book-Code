import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Union
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score,
)

from ..config import RANDOM_STATE


def _is_classification(y: Any) -> bool:
    if hasattr(y, 'dtype'):
        if y.dtype.kind in ('i', 'u'):
            return True
        if y.dtype.kind == 'f':
            unique_vals = np.unique(np.array(y))
            if len(unique_vals) <= 20:
                return True
    return False


def model_workflow(
    model: Any,
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    task: str = "auto",
    model_name: str = "",
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    is_class = _is_classification(y) if task == "auto" else (task == "classification")

    scores: Dict[str, float] = {}

    if is_class:
        scores["train_accuracy"] = float(accuracy_score(y_train, y_pred_train))
        scores["test_accuracy"] = float(accuracy_score(y_test, y_pred_test))
        scores["train_precision"] = float(precision_score(y_train, y_pred_train, average="weighted", zero_division=0))
        scores["test_precision"] = float(precision_score(y_test, y_pred_test, average="weighted", zero_division=0))
        scores["train_recall"] = float(recall_score(y_train, y_pred_train, average="weighted", zero_division=0))
        scores["test_recall"] = float(recall_score(y_test, y_pred_test, average="weighted", zero_division=0))
        scores["train_f1"] = float(f1_score(y_train, y_pred_train, average="weighted", zero_division=0))
        scores["test_f1"] = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
    else:
        scores["train_mse"] = float(mean_squared_error(y_train, y_pred_train))
        scores["test_mse"] = float(mean_squared_error(y_test, y_pred_test))
        scores["train_r2"] = float(r2_score(y_train, y_pred_train))
        scores["test_r2"] = float(r2_score(y_test, y_pred_test))
        scores["train_rmse"] = float(np.sqrt(scores["train_mse"]))
        scores["test_rmse"] = float(np.sqrt(scores["test_mse"]))

    feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else [f"feature_{i}" for i in range(X.shape[1])]

    result = {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred_train": y_pred_train,
        "y_pred_test": y_pred_test,
        "scores": scores,
        "is_classification": is_class,
        "feature_names": feature_names,
        "model_name": model_name,
    }

    print(f"\n=== {model_name or type(model).__name__} Results ===")
    for metric, value in scores.items():
        print(f"  {metric}: {value:.4f}")

    return result
