import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Union, List, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


def calculate_classification_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    if y_proba is not None and y_proba.ndim > 1:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
        except Exception:
            pass

    return metrics


def calculate_regression_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
) -> Dict[str, float]:
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_confusion_matrix(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    normalize: Optional[str] = None,
) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, normalize=normalize)


def get_classification_report(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    output_dict: bool = False,
) -> Union[str, Dict[str, Any]]:
    return classification_report(y_true, y_pred, output_dict=output_dict, zero_division=0)


def compare_models(
    results: List[Dict[str, Any]],
    metrics: Optional[List[str]] = None,
) -> pd.DataFrame:
    rows = []
    for result in results:
        row = {"model": result.get("model_name", "Unknown")}
        scores = result.get("scores", {})
        if metrics:
            for m in metrics:
                row[m] = scores.get(m, None)
        else:
            row.update(scores)
        rows.append(row)
    return pd.DataFrame(rows)


def print_metrics(metrics: Dict[str, float], title: str = "Metrics") -> None:
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")
    for key, value in metrics.items():
        print(f"  {key:20s}: {value:.4f}")
    print(f"{'='*50}\n")
