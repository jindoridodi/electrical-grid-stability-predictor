import builtins
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from modules.clustering import benchmark_clusters


class FakeEmeans:
    def __init__(self, dimensions, clusters, nepochs, seed):
        self.dimensions = dimensions

    def train(self, features):
        centroids = np.vstack(
            [-np.ones(self.dimensions), np.ones(self.dimensions)]
        ).astype(np.float32)
        return centroids, None


class ClusteringBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.X_dev = pd.DataFrame(
            [
                [-1.1, -0.9],
                [-0.9, -1.1],
                [-1.0, -1.0],
                [-1.2, -0.8],
                [1.1, 0.9],
                [0.9, 1.1],
                [1.0, 1.0],
                [1.2, 0.8],
            ],
            columns=["x1", "x2"],
        )
        self.y_dev = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
        self.X_test = self.X_dev.copy()
        self.y_test = self.y_dev.copy()

    def test_benchmark_clusters_returns_metrics_for_both_methods(self):
        results, models = benchmark_clusters(
            self.X_dev,
            self.y_dev,
            self.X_test,
            self.y_test,
            RANDOM_STATE=42,
            emmeans_factory=FakeEmeans,
        )

        self.assertEqual(set(results["model"]), {"k_means", "e_means"})
        self.assertEqual(set(models), {"k_means", "e_means"})
        self.assertTrue((results["accuracy"] == 1.0).all())
        for column in (
            "training_seconds",
            "training_cpu_seconds",
            "training_avg_cpu_cores",
            "training_peak_rss_mib",
            "inference_ms_per_1000_rows",
            "inference_cpu_seconds_5_batches",
            "inference_avg_cpu_cores",
            "inference_peak_rss_mib",
        ):
            self.assertTrue(np.isfinite(results[column]).all(), column)

    def test_missing_emeans_source_has_setup_guidance(self):
        original_import = builtins.__import__

        def import_without_emeans(name, *args, **kwargs):
            if name == "faiss.contrib.e_means":
                raise ModuleNotFoundError("missing pinned E-means source", name=name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_emeans):
            with self.assertRaisesRegex(RuntimeError, "not installed.*notebook setup"):
                benchmark_clusters(
                    self.X_dev,
                    self.y_dev,
                    self.X_test,
                    self.y_test,
                )


if __name__ == "__main__":
    unittest.main()
