from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report,
)


def _is_classification(y: np.ndarray) -> bool:
    if hasattr(y, "dtype"):
        if y.dtype.kind in ("i", "u"):
            return True
        if y.dtype.kind == "f":
            unique_vals = np.unique(y)
            return len(unique_vals) <= 10 or np.all(np.equal(np.mod(unique_vals, 1), 0))
    return False


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return accuracy_score(y_true, y_pred)


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    task: Optional[str] = None,
) -> Dict[str, Any]:
    if task is None:
        task = "classification" if _is_classification(y_true) else "regression"

    if task == "classification":
        return evaluate_classification(y_true, y_pred, y_proba)
    else:
        return evaluate_regression(y_true, y_pred)


def print_metrics(metrics: Dict[str, Any]) -> None:
    if "accuracy" in metrics:
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Precision (macro): {metrics['precision_macro']:.4f}")
        print(f"Recall (macro): {metrics['recall_macro']:.4f}")
        print(f"F1 (macro): {metrics['f1_macro']:.4f}")
    else:
        print(f"MSE: {metrics['mse']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"R2: {metrics['r2']:.4f}")
