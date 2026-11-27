"""
Unit tests for the metrics calculation engine and ECE calibration.
"""

import unittest
import numpy as np
from ml.metrics import compute_classification_metrics, compute_ece


class TestMetricsEngine(unittest.TestCase):

    def test_metrics_calculation(self):
        class_names = ["agricultural", "airplane", "forest"]
        y_true = [0, 1, 2, 0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 1, 1, 0, 1, 2]  # 8 / 9 correct
        y_probs = np.array([
            [0.9, 0.05, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.05, 0.9],
            [0.85, 0.1, 0.05],
            [0.2, 0.7, 0.1],
            [0.1, 0.6, 0.3],  # misclassified
            [0.95, 0.02, 0.03],
            [0.05, 0.9, 0.05],
            [0.1, 0.1, 0.8]
        ])

        results = compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_probs=y_probs,
            class_names=class_names
        )

        self.assertAlmostEqual(results["accuracy"], 8 / 9, places=3)
        self.assertGreater(results["macro_precision"], 0.7)
        self.assertGreater(results["macro_recall"], 0.7)
        self.assertGreater(results["macro_f1"], 0.7)
        self.assertEqual(results["total_samples"], 9)
        self.assertEqual(results["correct_predictions"], 8)
        self.assertEqual(results["incorrect_predictions"], 1)
        self.assertEqual(len(results["per_class_metrics"]), 3)
        self.assertGreaterEqual(results["ece"], 0.0)

    def test_ece_perfect_calibration(self):
        y_true = np.array([0, 1])
        y_probs = np.array([[1.0, 0.0], [0.0, 1.0]])
        ece = compute_ece(y_true, y_probs)
        self.assertAlmostEqual(ece, 0.0, places=4)


if __name__ == "__main__":
    unittest.main()

