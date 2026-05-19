import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from ..config import (
    get_data_read_path,
    DATA_RAW_DIR,
    RANDOM_STATE,
)


def list_available_datasets() -> List[str]:
    datasets = [
        "example_data",
        "example_missing_data",
        "house_prices",
    ]
    return datasets


def load_example_data() -> pd.DataFrame:
    filepath = get_data_read_path("example_data")
    return pd.read_csv(filepath)


def load_missing_data() -> pd.DataFrame:
    filepath = get_data_read_path("example_missing_data")
    return pd.read_csv(filepath)


def load_house_prices() -> pd.DataFrame:
    filepath = get_data_read_path("house_prices")
    return pd.read_csv(filepath)


def load_dataset(name: str) -> pd.DataFrame:
    loaders = {
        "example_data": load_example_data,
        "example_missing_data": load_missing_data,
        "house_prices": load_house_prices,
    }
    if name not in loaders:
        raise ValueError(
            f"Unknown dataset: {name}. "
            f"Available: {list(loaders.keys())}"
        )
    return loaders[name]()


def create_synthetic_regression(
    n_samples: int = 100,
    n_features: int = 5,
    noise: float = 0.1,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    np.random.seed(random_state)
    X = np.random.randn(n_samples, n_features)
    true_coeff = np.array([1.5, -2.0, 0.8, 3.0, -1.2])[:n_features]
    y = X @ true_coeff + np.random.randn(n_samples) * noise
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return X, y, feature_names


def create_synthetic_classification(
    n_samples: int = 100,
    n_features: int = 5,
    n_informative: int = 3,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    np.random.seed(random_state)
    X = np.random.randn(n_samples, n_features)
    weights = np.array([2.0, -1.5, 1.0] + [0.0] * (n_features - n_informative))
    logits = X @ weights
    prob = 1 / (1 + np.exp(-logits))
    y = (prob > 0.5).astype(int)
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return X, y, feature_names
