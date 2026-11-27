"""
Unit tests for the ArtifactManager service and path contracts.
"""

import shutil
import unittest
from pathlib import Path
from services.artifact_manager import ArtifactManager

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestArtifactSaving(unittest.TestCase):

    @classmethod
    def tearDownClass(cls):
        # Clean up temporary test artifacts
        for root in ["models", "metrics"]:
            test_dir = PROJECT_ROOT / root / "uc_merced" / "TEST_EXP_001"
            if test_dir.exists():
                shutil.rmtree(test_dir, ignore_errors=True)

    def test_directory_contracts(self):
        mgr = ArtifactManager("uc_merced", "TEST_EXP_001")

        m_dir = mgr.get_model_dir("ResNet50")
        met_dir = mgr.get_metrics_dir("ResNet50")
        comp_dir = mgr.get_comparison_dir()

        self.assertTrue(m_dir.exists())
        self.assertTrue(met_dir.exists())
        self.assertTrue(comp_dir.exists())

        # Verify path conventions matching PRD §11 & §12
        self.assertIn("models/uc_merced/TEST_EXP_001/ResNet50", m_dir.as_posix())
        self.assertIn("metrics/uc_merced/TEST_EXP_001/ResNet50", met_dir.as_posix())
        self.assertIn("metrics/uc_merced/TEST_EXP_001/comparison", comp_dir.as_posix())

    def test_sha256_computation(self):
        dummy_file = PROJECT_ROOT / "tests" / "test_artifact_saving.py"
        checksum = ArtifactManager.compute_sha256(dummy_file)
        self.assertEqual(len(checksum), 64)


if __name__ == "__main__":
    unittest.main()

