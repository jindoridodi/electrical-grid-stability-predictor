from .benchmark import measure as measure_resources


def benchmark_clusters(X_dev, y_dev, X_test, y_test, RANDOM_STATE=42):
    import pickle
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                                 adjusted_rand_score, pairwise_distances_argmin_min)
    from sklearn.preprocessing import StandardScaler

    try:
        from faiss.contrib.e_means import NumpyEmeans
    except ModuleNotFoundError as exc:
        if exc.name != "faiss.contrib.e_means":
            raise
        # Some FAISS wheels predate E-means; use its official Python source with the wheel.
        import subprocess
        import tempfile
        from pathlib import Path
        import faiss.contrib

        faiss_source_dir = tempfile.TemporaryDirectory(prefix="faiss-emeans-")
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/facebookresearch/faiss.git", faiss_source_dir.name], check=True)
        subprocess.run(["git", "-C", faiss_source_dir.name, "sparse-checkout", "set",
                        "faiss/contrib/e_means"], check=True)
        revision = subprocess.check_output(["git", "-C", faiss_source_dir.name, "rev-parse", "HEAD"], text=True).strip()
        print("FAISS E-means source revision:", revision)
        faiss.contrib.__path__.append(str(Path(faiss_source_dir.name) / "faiss" / "contrib"))
        from faiss.contrib.e_means import NumpyEmeans


    def fit_cluster_baseline(name):
        scaler = StandardScaler().fit(X_dev)
        train = np.ascontiguousarray(scaler.transform(X_dev), dtype=np.float32)
        if name == "k_means":
            clusterer = KMeans(n_clusters=2, n_init=1, random_state=RANDOM_STATE).fit(train)
            centroids = clusterer.cluster_centers_
        else:
            clusterer = NumpyEmeans(train.shape[1], 2, nepochs=5, seed=RANDOM_STATE)
            centroids, _ = clusterer.train(train)
        # Reassign using final centroids: E-means' last-pass labels can be stale.
        assignments, _ = pairwise_distances_argmin_min(train, centroids)
        labels = np.asarray(y_dev, dtype=int)
        default_label = int(np.bincount(labels, minlength=2).argmax())
        cluster_labels = []
        for cluster in range(2):
            counts = np.bincount(labels[assignments == cluster], minlength=2)
            cluster_labels.append(default_label if counts[0] == counts[1] else int(counts.argmax()))
        return scaler, np.asarray(centroids), np.asarray(cluster_labels)


    def predict_clusters(artifact, features):
        scaler, centroids, cluster_labels = artifact
        scaled = np.ascontiguousarray(scaler.transform(features), dtype=np.float32)
        assignments, distances = pairwise_distances_argmin_min(scaled, centroids)
        return cluster_labels[assignments], assignments, distances


    cluster_rows = []
    cluster_models = {}
    for name in ("k_means", "e_means"):
        artifact, fit_stats = measure_resources(lambda: fit_cluster_baseline(name))
        cluster_models[name] = artifact
        predictions, assignments, distances = predict_clusters(artifact, X_test)
        _, inference_stats = measure_resources(
            lambda: [predict_clusters(artifact, X_test) for _ in range(5)]
        )
        cluster_rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
            "stable_recall": recall_score(y_test, predictions, pos_label=0, zero_division=0),
            "unstable_recall": recall_score(y_test, predictions, pos_label=1, zero_division=0),
            "adjusted_rand_index": adjusted_rand_score(y_test, assignments),
            "test_mean_squared_distance": np.mean(distances ** 2),
            "training_seconds": fit_stats["wall_seconds"],
            "training_cpu_seconds": fit_stats["cpu_seconds"],
            "training_avg_cpu_cores": fit_stats["average_cpu_cores"],
            "training_peak_rss_mib": fit_stats["peak_rss_mib"],
            "inference_ms_per_1000_rows": inference_stats["wall_seconds"] * 1_000_000 / (5 * len(X_test)),
            "inference_cpu_seconds_5_batches": inference_stats["cpu_seconds"],
            "inference_avg_cpu_cores": inference_stats["average_cpu_cores"],
            "inference_peak_rss_mib": inference_stats["peak_rss_mib"],
            "model_size_kib": len(pickle.dumps(artifact, protocol=pickle.HIGHEST_PROTOCOL)) / 1024,
        })

    cluster_results = pd.DataFrame(cluster_rows)
    return cluster_results, cluster_models
