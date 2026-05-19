from __future__ import annotations

import os
from enum import Enum
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

RANDOM_STATE = 42


class TaskType(Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    feature_columns: List[str]
    target_columns: List[str]
    task_type: TaskType
    description: str = ""
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"Dataset(n_samples={len(self.X)}, n_features={len(self.feature_columns)}, "
            f"task={self.task_type.value})"
        )


def _make_synth_classification(n_samples: int = 1000, n_features: int = 10) -> Dataset:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        random_state=RANDOM_STATE,
    )
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return Dataset(
        X=X,
        y=y,
        feature_columns=feature_names,
        target_columns=["class"],
        task_type=TaskType.CLASSIFICATION,
        description="Synthetic classification dataset from sklearn.make_classification",
    )


def _make_synth_regression(n_samples: int = 1000, n_features: int = 10) -> Dataset:
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=5,
        noise=0.1,
        random_state=RANDOM_STATE,
    )
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return Dataset(
        X=X,
        y=y,
        feature_columns=feature_names,
        target_columns=["target"],
        task_type=TaskType.REGRESSION,
        description="Synthetic regression dataset from sklearn.make_regression",
    )


def _make_health_data(n_samples: int = 200) -> Dataset:
    np.random.seed(RANDOM_STATE)
    height = np.random.normal(170, 10, n_samples)
    weight = np.random.normal(70, 15, n_samples)
    age = np.random.randint(18, 80, n_samples)
    gender = np.random.randint(0, 2, n_samples)

    bmi = weight / ((height / 100) ** 2)
    health_condition = ((bmi > 30) | (age > 60)).astype(int)

    X = np.column_stack([height, weight, age, gender])
    feature_names = ["Height", "Weight", "Age", "Gender"]

    return Dataset(
        X=X,
        y=health_condition,
        feature_columns=feature_names,
        target_columns=["Health Condition"],
        task_type=TaskType.CLASSIFICATION,
        description="Synthetic health data for Chapter 4 Decision Tree example",
    )


def _load_csv(filepath: str, target_column: Optional[str] = None) -> Dataset:
    df = pd.read_csv(filepath)

    if target_column is None:
        target_column = df.columns[-1]

    feature_cols = [c for c in df.columns if c != target_column]
    X = df[feature_cols].values
    y = df[target_column].values

    if y.dtype.kind in ("i", "u") or len(np.unique(y)) <= 10:
        task_type = TaskType.CLASSIFICATION
    else:
        task_type = TaskType.REGRESSION

    return Dataset(
        X=X,
        y=y,
        feature_columns=feature_cols,
        target_columns=[target_column],
        task_type=task_type,
        description=f"Loaded from {os.path.basename(filepath)}",
        metadata={"filepath": filepath},
    )


_DATASET_REGISTRY = {
    "synth_classification": _make_synth_classification,
    "synth_regression": _make_synth_regression,
    "health_data": _make_health_data,
}


def load(name: str, **kwargs: Any) -> Dataset:
    if name in _DATASET_REGISTRY:
        return _DATASET_REGISTRY[name](**kwargs)

    if os.path.exists(name):
        return _load_csv(name, **kwargs)

    raise ValueError(
        f"Unknown dataset: {name}. "
        f"Available datasets: {list(_DATASET_REGISTRY.keys())}"
    )


def list_datasets() -> List[str]:
    return list(_DATASET_REGISTRY.keys())


def make_dataset(name: str, **kwargs: Any) -> Dataset:
    return load(name, **kwargs)
