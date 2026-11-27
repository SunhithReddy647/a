"""
Unit and integration tests for dataset splitting and manifest generation.
"""

import unittest
import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestDataSplits(unittest.TestCase):

    def test_uc_merced_manifests_exist(self):
        manifest_dir = PROJECT_ROOT / "datasets" / "manifests" / "uc_merced"
        required_files = [
            "class_to_index.json",
            "class_distribution.csv",
            "train_manifest.csv",
            "validation_manifest.csv",
            "test_manifest.csv",
            "duplicate_groups.csv",
            "split_verification.json",
            "dataset_summary.json",
            "data_quality_report.txt"
        ]
        for f in required_files:
            p = manifest_dir / f
            self.assertTrue(p.exists(), f"Missing required manifest: {f}")
            self.assertGreater(p.stat().st_size, 0, f"Manifest file is empty: {f}")

    def test_uc_merced_counts(self):
        manifest_dir = PROJECT_ROOT / "datasets" / "manifests" / "uc_merced"
        with open(manifest_dir / "dataset_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)

        self.assertEqual(summary["total_images"], 2100)
        self.assertEqual(summary["valid_images"], 2100)
        self.assertEqual(summary["corrupted_images"], 0)
        self.assertEqual(summary["num_classes"], 21)
        self.assertEqual(summary["split_counts"]["train"], 1470)
        self.assertEqual(summary["split_counts"]["val"], 315)
        self.assertEqual(summary["split_counts"]["test"], 315)
        self.assertTrue(summary["leakage_verified"])

    def test_nwpu_resisc45_counts(self):
        manifest_dir = PROJECT_ROOT / "datasets" / "manifests" / "nwpu_resisc45"
        if not (manifest_dir / "dataset_summary.json").exists():
            self.skipTest("NWPU-RESISC45 dataset not downloaded")
        with open(manifest_dir / "dataset_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)

        self.assertEqual(summary["total_images"], 31500)
        self.assertEqual(summary["valid_images"], 31500)
        self.assertEqual(summary["corrupted_images"], 0)
        self.assertEqual(summary["num_classes"], 45)
        self.assertEqual(summary["split_counts"]["train"], 6300)
        self.assertEqual(summary["split_counts"]["val"], 3150)
        self.assertEqual(summary["split_counts"]["test"], 22050)
        self.assertTrue(summary["leakage_verified"])


if __name__ == "__main__":
    unittest.main()

