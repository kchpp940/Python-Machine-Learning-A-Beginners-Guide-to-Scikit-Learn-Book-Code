import pandas as pd
import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Union, Dict
from pathlib import Path

from ..config import (
    get_data_read_path,
    get_data_path,
    DATA_RAW_DIR,
    RANDOM_STATE,
)


class TaskType(Enum):
    REGRESSION = "regression"
    CLASSIFICATION = "classification"
    CLUSTERING = "clustering"


@dataclass
class Dataset:
    X: Union[np.ndarray, pd.DataFrame]
    y: Optional[Union[np.ndarray, pd.Series]] = None
    feature_columns: List[str] = field(default_factory=list)
    target_columns: List[str] = field(default_factory=list)
    task_type: TaskType = TaskType.REGRESSION
    name: str = ""
    description: str = ""

    def as_dataframe(self) -> "Dataset":
        X_df = pd.DataFrame(self.X, columns=self.feature_columns) if isinstance(self.X, np.ndarray) else self.X
        y_series = pd.Series(self.y, name=self.target_columns[0] if self.target_columns else "target") if isinstance(self.y, np.ndarray) else self.y
        return Dataset(
            X=X_df,
            y=y_series,
            feature_columns=self.feature_columns,
            target_columns=self.target_columns,
            task_type=self.task_type,
            name=self.name,
            description=self.description,
        )


def _make_regression(n_samples: int = 100, n_features: int = 5, noise: float = 0.1) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    np.random.seed(RANDOM_STATE)
    X = np.random.randn(n_samples, n_features)
    true_coeff = np.array([1.5, -2.0, 0.8, 3.0, -1.2])[:n_features]
    y = X @ true_coeff + np.random.randn(n_samples) * noise
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return X, y, feature_names


def _make_classification(n_samples: int = 100, n_features: int = 5, n_informative: int = 3) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    np.random.seed(RANDOM_STATE)
    X = np.random.randn(n_samples, n_features)
    weights = np.array([2.0, -1.5, 1.0] + [0.0] * (n_features - n_informative))
    logits = X @ weights
    prob = 1 / (1 + np.exp(-logits))
    y = (prob > 0.5).astype(int)
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return X, y, feature_names


def _load_csv(filepath: Path, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[pd.Series], List[str], List[str]]:
    df = pd.read_csv(filepath)
    feature_cols = list(df.columns)
    target_cols = []

    y = None
    if target_col and target_col in df.columns:
        y = df[target_col]
        feature_cols.remove(target_col)
        target_cols = [target_col]
        X = df[feature_cols]
    else:
        X = df

    return X, y, feature_cols, target_cols


SYNTHETIC_DATASETS = {
    "synth_simple_reg": {
        "builder": lambda: _make_regression(n_samples=50, n_features=1),
        "task_type": TaskType.REGRESSION,
        "description": "Simple regression with 1 feature",
    },
    "synth_savings": {
        "builder": lambda: _make_regression(n_samples=100, n_features=5, noise=0.2),
        "task_type": TaskType.REGRESSION,
        "description": "Multi-feature regression dataset (savings prediction)",
    },
    "synth_classification_small": {
        "builder": lambda: _make_classification(n_samples=100, n_features=5),
        "task_type": TaskType.CLASSIFICATION,
        "description": "Small classification dataset",
    },
    "synth_health": {
        "builder": lambda: (
            np.random.randn(200, 4),
            np.random.randint(0, 2, 200),
            ["Height", "Weight", "Age", "Gender"],
        ),
        "task_type": TaskType.CLASSIFICATION,
        "description": "Synthetic health classification dataset (4 features)",
    },
}

CSV_DATASETS = {
    "example_data": {
        "path_key": "example_data",
        "target_col": None,
        "task_type": TaskType.CLASSIFICATION,
    },
    "example_missing_data": {
        "path_key": "example_missing_data",
        "target_col": None,
        "task_type": TaskType.CLASSIFICATION,
    },
    "house_prices": {
        "path_key": "house_prices",
        "target_col": "price",
        "task_type": TaskType.REGRESSION,
    },
}


def load(dataset_name: str, as_dataframe: bool = False) -> Dataset:
    if dataset_name in SYNTHETIC_DATASETS:
        spec = SYNTHETIC_DATASETS[dataset_name]
        X, y, feature_names = spec["builder"]()
        ds = Dataset(
            X=X,
            y=y,
            feature_columns=feature_names,
            target_columns=["target"] if y is not None else [],
            task_type=spec["task_type"],
            name=dataset_name,
            description=spec["description"],
        )
        return ds.as_dataframe() if as_dataframe else ds

    if dataset_name in CSV_DATASETS:
        spec = CSV_DATASETS[dataset_name]
        filepath = get_data_read_path(spec["path_key"])
        X, y, feature_cols, target_cols = _load_csv(filepath, spec["target_col"])
        ds = Dataset(
            X=X,
            y=y,
            feature_columns=feature_cols,
            target_columns=target_cols,
            task_type=spec["task_type"],
            name=dataset_name,
            description=f"CSV dataset from {filepath.name}",
        )
        return ds.as_dataframe() if as_dataframe else ds

    raise ValueError(
        f"Unknown dataset: {dataset_name}. "
        f"Available: {list(SYNTHETIC_DATASETS.keys()) + list(CSV_DATASETS.keys())}"
    )


def list_datasets() -> Dict[str, Dict]:
    return {
        **{name: {"type": "synthetic", **spec} for name, spec in SYNTHETIC_DATASETS.items()},
        **{name: {"type": "csv", **spec} for name, spec in CSV_DATASETS.items()},
    }
