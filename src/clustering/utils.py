import numpy as np
import pandas as pd
from typing import Optional, Tuple, Union, Callable, Any, Dict
from dataclasses import dataclass, field
import matplotlib.pyplot as plt

from ..config import RANDOM_STATE


@dataclass
class ClusteringResult:
    labels: np.ndarray
    cluster_centers: Optional[np.ndarray] = None
    n_clusters: int = 0
    model: Any = None
    data: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def labels_(self) -> np.ndarray:
        return self.labels

    def cluster_centers_(self) -> Optional[np.ndarray]:
        return self.cluster_centers


def generate_blobs(
    n_samples: int = 150,
    n_features: int = 2,
    centers: int = 3,
    random_state: int = RANDOM_STATE,
    cluster_std: float = 1.0,
) -> np.ndarray:
    np.random.seed(random_state)
    data = []
    for i in range(centers):
        center = np.random.randn(n_features) * 5
        samples = np.random.randn(n_samples // centers, n_features) * cluster_std + center
        data.append(samples)
    return np.vstack(data)


def generate_shifted_blobs(
    n_samples: int = 150,
    n_features: int = 2,
    random_state: int = RANDOM_STATE,
    shift: float = 5.0,
    n_clusters: int = 3,
) -> np.ndarray:
    np.random.seed(random_state)
    data = []
    for i in range(n_clusters):
        center = np.ones(n_features) * shift * i
        samples = np.random.randn(n_samples // n_clusters, n_features) + center
        data.append(samples)
    return np.vstack(data)


def generate_simple_dbscan() -> np.ndarray:
    return np.array([
        [1, 2], [2, 2], [2, 3], [8, 7], [8, 8], [25, 80],
        [3, 2], [7, 8], [9, 7], [24, 79], [23, 78],
    ])


def generate_dbscan_demo(random_state: int = RANDOM_STATE) -> np.ndarray:
    np.random.seed(random_state)
    n1, n2, n3 = 100, 100, 50
    c1 = np.random.randn(n1, 2) * 0.3 + [0, 0]
    c2 = np.random.randn(n2, 2) * 0.3 + [2, 2]
    c3 = np.random.randn(n3, 2) * 0.3 + [-2, 2]
    noise = np.random.uniform(-4, 4, (20, 2))
    return np.vstack([c1, c2, c3, noise])


def generate_dbscan_customer(n_samples: int = 100, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    np.random.seed(random_state)
    age = np.random.randint(18, 70, n_samples)
    income = np.random.randint(20000, 150000, n_samples)
    spend_score = np.random.randint(1, 100, n_samples)
    return pd.DataFrame({
        'Age': age,
        'Annual Income (k$)': income / 1000,
        'Spending Score (1-100)': spend_score,
    })


def generate_gaussian_mixture(
    n_samples: int = 500,
    n_features: int = 2,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    np.random.seed(random_state)
    n_comp = 3
    samples_per_comp = n_samples // n_comp
    data = []
    for i in range(n_comp):
        mean = np.random.randn(n_features) * 3
        cov = np.eye(n_features) * 0.5
        samples = np.random.multivariate_normal(mean, cov, samples_per_comp)
        data.append(samples)
    return np.vstack(data)


def run_clustering(
    model: Any,
    data: Union[np.ndarray, pd.DataFrame],
    model_name: str = "",
    title: Optional[Union[str, Callable[[Any], str]]] = None,
    xlabel: str = "Feature 1",
    ylabel: str = "Feature 2",
    plot: bool = True,
) -> ClusteringResult:
    if isinstance(data, pd.DataFrame):
        X = data.values
    else:
        X = data

    labels = model.fit_predict(X)

    cluster_centers = None
    if hasattr(model, 'cluster_centers_'):
        cluster_centers = model.cluster_centers_

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    result = ClusteringResult(
        labels=labels,
        cluster_centers=cluster_centers,
        n_clusters=n_clusters,
        model=model,
        data=X,
        metadata={"model_name": model_name},
    )

    if plot and X.shape[1] >= 2:
        plt.figure(figsize=(10, 6))
        scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6)
        if cluster_centers is not None:
            plt.scatter(
                cluster_centers[:, 0], cluster_centers[:, 1],
                c='red', marker='x', s=200, linewidths=3, label='Centroids'
            )
        plt.colorbar(scatter, label='Cluster')
        plot_title = title if isinstance(title, str) else (title(result) if callable(title) else model_name)
        plt.title(plot_title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.show()

    return result
