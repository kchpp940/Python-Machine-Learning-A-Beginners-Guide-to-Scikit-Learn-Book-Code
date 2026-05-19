import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from clustering_utils import (
    generate_shifted_blobs,
    generate_gaussian_mixture,
    generate_dbscan_demo,
    generate_dbscan_customer,
    generate_simple_dbscan,
    generate_blobs,
    plot_clusters,
    summarize_clustering,
    print_clustering_summary,
)


def run_kmeans():
    print("=" * 60)
    print("5.2 K-MEANS CLUSTERING")
    print("=" * 60)

    ds = generate_shifted_blobs(n_samples=150, n_features=2, random_state=42, shift=5.0, n_clusters=3)
    X = ds.X

    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)
    y_pred = kmeans.predict(X)

    result = summarize_clustering(y_pred, "K-Means")
    result.cluster_centers = kmeans.cluster_centers_
    print_clustering_summary(result)

    print("Cluster assignments:", kmeans.labels_)
    print("Cluster centroids:\n", kmeans.cluster_centers_)

    plot_clusters(
        X, y_pred,
        title="K-means Clustering",
        centroids=kmeans.cluster_centers_,
        show=True
    )

    return result


def run_agglomerative():
    print("\n" + "=" * 60)
    print("5.3 HIERARCHICAL CLUSTERING (Agglomerative)")
    print("=" * 60)

    ds = generate_blobs(n_samples=150, n_features=2, centers=3, random_state=0, cluster_std=1.0)
    X = ds.X

    agg_clustering = AgglomerativeClustering(n_clusters=3)
    agg_clustering.fit(X)

    result = summarize_clustering(agg_clustering.labels_, "Agglomerative")
    print_clustering_summary(result)

    plot_clusters(
        X, agg_clustering.labels_,
        title="Agglomerative Clustering",
        show=True
    )

    return result


def run_dbscan_simple():
    print("\n" + "=" * 60)
    print("5.4 DBSCAN - Simple Example")
    print("=" * 60)

    ds = generate_simple_dbscan()
    X = ds.X

    dbscan = DBSCAN(eps=3, min_samples=2)
    dbscan.fit(X)

    result = summarize_clustering(dbscan.labels_, "DBSCAN (Simple)")
    print_clustering_summary(result)
    print("Cluster labels:", dbscan.labels_)


def run_dbscan_demo():
    print("\n" + "=" * 60)
    print("5.4 DBSCAN - Demo with Random Data")
    print("=" * 60)

    ds = generate_dbscan_demo(random_state=123)
    X = ds.X

    dbscan = DBSCAN(eps=0.5, min_samples=5)
    y_pred = dbscan.fit_predict(X)

    result = summarize_clustering(y_pred, "DBSCAN (Demo)")
    print_clustering_summary(result)

    plot_clusters(
        X, y_pred,
        title="DBSCAN Clustering",
        xlabel="Feature 1",
        ylabel="Feature 2",
        show=True
    )

    return result


def run_dbscan_customer():
    print("\n" + "=" * 60)
    print("5.4 DBSCAN - Customer Segmentation Example")
    print("=" * 60)

    ds = generate_dbscan_customer(n_samples=100, random_state=0)
    X = ds.X

    db = DBSCAN(eps=0.3, min_samples=5).fit(X)

    result = summarize_clustering(db.labels_, "DBSCAN (Customer)")
    print_clustering_summary(result)

    plot_clusters(
        X, db.labels_,
        title=f"Estimated number of clusters: {result.n_clusters}",
        show=True
    )

    return result


def run_gmm():
    print("\n" + "=" * 60)
    print("5.5 GMM (GAUSSIAN MIXTURE MODEL)")
    print("=" * 60)

    ds = generate_gaussian_mixture(n_samples=500, n_features=2, random_state=0)
    X = ds.X

    gmm = GaussianMixture(n_components=3, random_state=0)
    gmm.fit(X)
    labels = gmm.predict(X)

    result = summarize_clustering(labels, "Gaussian Mixture Model")
    result.cluster_centers = gmm.means_
    print_clustering_summary(result)

    plot_clusters(
        X, labels,
        title="Customer Segmentation using GMM",
        xlabel="Age",
        ylabel="Purchase Amount",
        centroids=gmm.means_,
        show=True
    )

    return result


if __name__ == "__main__":
    run_kmeans()
    run_agglomerative()
    run_dbscan_simple()
    run_dbscan_demo()
    run_dbscan_customer()
    run_gmm()
    print("\n" + "=" * 60)
    print("All clustering algorithms completed successfully!")
    print("=" * 60)
