"""
Rigorous tests for zero data leakage across train, val, and test splits.
"""

import unittest
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestLeakage(unittest.TestCase):

    def _verify_no_leakage(self, dataset_name: str):
        manifest_dir = PROJECT_ROOT / "datasets" / "manifests" / dataset_name

        train_rows = self._read_manifest(manifest_dir / "train_manifest.csv")
        val_rows = self._read_manifest(manifest_dir / "validation_manifest.csv")
        test_rows = self._read_manifest(manifest_dir / "test_manifest.csv")

        train_paths = {r["path"] for r in train_rows}
        val_paths = {r["path"] for r in val_rows}
        test_paths = {r["path"] for r in test_rows}

        train_md5s = {r["md5"] for r in train_rows}
        val_md5s = {r["md5"] for r in val_rows}
        test_md5s = {r["md5"] for r in test_rows}

        # Check path intersections
        self.assertEqual(len(train_paths & val_paths), 0, f"Path leakage train-val in {dataset_name}")
        self.assertEqual(len(train_paths & test_paths), 0, f"Path leakage train-test in {dataset_name}")
        self.assertEqual(len(val_paths & test_paths), 0, f"Path leakage val-test in {dataset_name}")

        # Check MD5 intersections (exact duplicate leakage)
        self.assertEqual(len(train_md5s & val_md5s), 0, f"MD5 duplicate leakage train-val in {dataset_name}")
        self.assertEqual(len(train_md5s & test_md5s), 0, f"MD5 duplicate leakage train-test in {dataset_name}")
        self.assertEqual(len(val_md5s & test_md5s), 0, f"MD5 duplicate leakage val-test in {dataset_name}")

    def _read_manifest(self, path: Path):
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return list(reader)

    def test_uc_merced_zero_leakage(self):
        self._verify_no_leakage("uc_merced")

    def test_nwpu_resisc45_zero_leakage(self):
        manifest_dir = PROJECT_ROOT / "datasets" / "manifests" / "nwpu_resisc45"
        if not (manifest_dir / "train_manifest.csv").exists():
            self.skipTest("NWPU-RESISC45 dataset not downloaded")
        self._verify_no_leakage("nwpu_resisc45")


if __name__ == "__main__":
    unittest.main()

