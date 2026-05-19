import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any
from collections import namedtuple

Dataset = namedtuple("Dataset", ["X", "y"])

DEFAULT_RANDOM_STATE = 42
DEFAULT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
NOISE_COLOR = "#000000"


@dataclass
class ClusteringResult:
    labels: np.ndarray
    n_clusters: int
    has_noise: bool = False
    cluster_centers: Optional[np.ndarray] = None
    algorithm: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def named_labels(self, prefix: str = "Cluster") -> List[str]:
        names = []
        for lbl in sorted(set(self.labels)):
            if lbl == -1 and self.has_noise:
                names.append("Noise")
            else:
                    names.append(f"{prefix} {lbl + 1 if lbl >= 0 else lbl}")
        return names


def generate_blobs(n_samples: int = 150, n_features: int = 2, centers: int = 3,
               random_state: int = DEFAULT_RANDOM_STATE,
               cluster_std: float = 1.0, center_box: Tuple[float, float] = (-10.0, 10.0)) -> Dataset:
    rng = np.random.RandomState(random_state)
    centers_arr = rng.uniform(center_box[0], center_box[1], size=(centers, n_features))
    X = np.vstack([
        rng.randn(n_samples // centers, n_features) * cluster_std + center
        for center in centers_arr
    ])
    y = np.concatenate([np.full(n_samples // centers, i) for i in range(centers)])
    return Dataset(X=X, y=y)


def generate_shifted_blobs(n_samples: int = 150, n_features: int = 2,
                           random_state: int = DEFAULT_RANDOM_STATE,
                           shift: float = 5.0, n_clusters: int = 3) -> Dataset:
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)
    n_per_cluster = n_samples // n_clusters
    for i in range(n_clusters):
        start = i * n_per_cluster
        end = start + n_per_cluster
        direction = rng.uniform(-shift, shift, size=n_features)
        X[start:end] += direction
    y = np.concatenate([np.full(n_per_cluster, i) for i in range(n_clusters)])
    return Dataset(X=X, y=y)


def generate_gaussian_mixture(n_samples: int = 500, n_features: int = 2,
                               random_state: int = DEFAULT_RANDOM_STATE,
                               means: Optional[List[List[float]]] = None,
                               covs: Optional[List[List[List[float]]]] = None) -> Dataset:
    rng = np.random.RandomState(random_state)
    if means is None:
        means = [[0, 0], [5, 5], [10, 0]]
    if covs is None:
        covs = [[[1, 0.3], [0.3, 2]], [[1, -0.3], [-0.3, 2]], [[1, 0], [0, 1]]]
    n_per_comp = n_samples // len(means)
    X_list = []
    y_list = []
    for i, (mean, cov) in enumerate(zip(means, covs)):
        X_list.append(rng.multivariate_normal(mean, cov, n_per_comp))
        y_list.append(np.full(n_per_comp, i))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return Dataset(X=X, y=y)


def generate_dbscan_demo(random_state: int = DEFAULT_RANDOM_STATE) -> Dataset:
    rng = np.random.RandomState(random_state)
    X = rng.randn(100, 2)
    return Dataset(X=X, y=None)


def generate_dbscan_customer(n_samples: int = 100, random_state: int = DEFAULT_RANDOM_STATE) -> Dataset:
    rng = np.random.RandomState(random_state)
    X = rng.rand(n_samples, 2)
    X[50:60, :] = 1.5 + 0.1 * rng.randn(10, 2)
    return Dataset(X=X, y=None)


def generate_simple_dbscan() -> Dataset:
    X = np.array([[1, 2], [2, 2], [2, 3], [8, 7], [8, 8], [25, 80]])
    return Dataset(X=X, y=None)


def _get_colors(n_labels: int, has_noise: bool = False) -> List[str]:
    colors = []
    if has_noise:
        colors.append(NOISE_COLOR)
        n_labels -= 1
    colors.extend(DEFAULT_COLORS[:n_labels])
    return colors


def plot_clusters(X: np.ndarray, labels: np.ndarray, title: str = "",
                 xlabel: str = "", ylabel: str = "",
                 centroids: Optional[np.ndarray] = None,
                 figsize: Tuple[int, int] = (8, 6),
                 show: bool = True, ax: Optional[plt.Axes] = None) -> plt.Axes:
    unique_labels = sorted(set(labels))
    has_noise = -1 in unique_labels
    colors = _get_colors(len(unique_labels), has_noise)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    label_to_color = dict(zip(unique_labels, colors))
    for lbl in unique_labels:
        mask = labels == lbl
        ax.scatter(X[mask, 0], X[mask, 1], c=[label_to_color[lbl]], label=f"Cluster {lbl}" if lbl != -1 else "Noise")
    if centroids is not None:
        ax.scatter(centroids[:, 0], centroids[:, 1], marker="x", s=200, c="red", label="Centroids", linewidths=3)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_comparison(X: np.ndarray, labels_dict: Dict[str, np.ndarray],
                  figsize: Tuple[int, int] = (15, 5),
                  titles: Optional[List[str]] = None) -> None:
    n_plots = len(labels_dict)
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]
    for ax, (name, labels) in zip(axes, labels_dict.items()):
        has_noise = -1 in labels
        unique_labels = sorted(set(labels))
        colors = _get_colors(len(unique_labels), has_noise)
        label_to_color = dict(zip(unique_labels, colors))
        for lbl in unique_labels:
            mask = labels == lbl
            ax.scatter(X[mask, 0], X[mask, 1], c=[label_to_color[lbl]], label=f"Cluster {lbl}" if lbl != -1 else "Noise")
        title = titles[list(labels_dict.keys()).index(name)] if titles else name
        ax.set_title(title)
        ax.legend()
    plt.tight_layout()
    plt.show()


def summarize_clustering(labels: np.ndarray, algorithm_name: str = "") -> ClusteringResult:
    unique_labels = sorted(set(labels))
    has_noise = -1 in unique_labels
    n_clusters = len(unique_labels) - (1 if has_noise else 0)
    return ClusteringResult(
        labels=labels,
        n_clusters=n_clusters,
        has_noise=has_noise,
        algorithm=algorithm_name,
    )


def get_cluster_sizes(labels: np.ndarray) -> Dict[int, int]:
    unique, counts = np.unique(labels, return_counts=True)
    return dict(zip(unique, counts))


def print_clustering_summary(result: ClusteringResult) -> None:
    print(f"=== {result.algorithm} Clustering Summary ===")
    print(f"Number of clusters: {result.n_clusters}")
    if result.has_noise:
        print("Contains noise points (label: -1)")
    print(f"Total samples: {len(result.labels)}")
    sizes = get_cluster_sizes(result.labels)
    for lbl, size in sizes.items():
        name = "Noise" if lbl == -1 else f"Cluster {lbl}"
        print(f"  {name}: {size} points")
    print()


def run_clustering(model, dataset: Dataset, name: str = "",
                   plot: bool = True, print_summary: bool = True,
                   **plot_kwargs) -> ClusteringResult:
    X = dataset.X
    labels = model.fit_predict(X) if hasattr(model, 'fit_predict') else model.fit(X).labels_
    result = summarize_clustering(labels, name)
    if hasattr(model, 'cluster_centers_'):
        result.cluster_centers = model.cluster_centers_
    elif hasattr(model, 'means_'):
        result.cluster_centers = model.means_
    if print_summary:
        print_clustering_summary(result)
    if plot:
        if 'title' in plot_kwargs and callable(plot_kwargs['title']):
            plot_kwargs['title'] = plot_kwargs['title'](result)
        centroids = result.cluster_centers if 'centroids' not in plot_kwargs else plot_kwargs.pop('centroids')
        plot_clusters(X, labels, centroids=centroids, **plot_kwargs)
    return result
