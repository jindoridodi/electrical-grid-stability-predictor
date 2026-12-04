import unittest
import pandas as pd

from modules.benchmark import PerformanceTarget, measure, select_cheapest_candidate


class MeasureTests(unittest.TestCase):
    def test_measure_returns_shared_resource_metrics(self):
        result, metrics = measure(lambda: "completed")

        self.assertEqual(result, "completed")
        self.assertEqual(
            set(metrics),
            {"wall_seconds", "cpu_seconds", "average_cpu_cores", "peak_rss_mib"},
        )
        self.assertGreater(metrics["wall_seconds"], 0)
        self.assertGreaterEqual(metrics["cpu_seconds"], 0)
        self.assertGreater(metrics["peak_rss_mib"], 0)
        self.assertAlmostEqual(
            metrics["average_cpu_cores"],
            metrics["cpu_seconds"] / metrics["wall_seconds"],
        )


class ConstrainedSelectionTests(unittest.TestCase):
    def test_selects_lowest_compute_model_meeting_every_validation_target(self):
        results = pd.DataFrame([
            {"model": "cheap_but_low_recall", "validation_accuracy": .99,
             "validation_unstable_recall": .80, "validation_macro_f1": .90,
             "total_compute_cpu_seconds": 1},
            {"model": "qualifying_slow", "validation_accuracy": .98,
             "validation_unstable_recall": .96, "validation_macro_f1": .96,
             "total_compute_cpu_seconds": 5},
            {"model": "qualifying_fast", "validation_accuracy": .97,
             "validation_unstable_recall": .95, "validation_macro_f1": .95,
             "total_compute_cpu_seconds": 2},
        ])

        self.assertEqual(select_cheapest_candidate(results), "qualifying_fast")
        self.assertIsNone(select_cheapest_candidate(
            results, PerformanceTarget(accuracy=1.0)
        ))

    def test_target_rejects_out_of_range_thresholds(self):
        with self.assertRaises(ValueError):
            PerformanceTarget(accuracy=1.1)


if __name__ == "__main__":
    unittest.main()
