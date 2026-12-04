import unittest

from modules.benchmark import measure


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


if __name__ == "__main__":
    unittest.main()
