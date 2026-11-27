"""
AeroVision AI - Artifact Manager Service
Enforces strict experiment-based folder hierarchies and verifies checkpoint & metric integrity.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ArtifactManager:
    """
    Manages experiment directory paths and verifies artifact integrity according to PRD §11 & §12.
    """

    def __init__(self, dataset_name: str, experiment_id: str, base_dir: Optional[Path] = None):
        self.dataset_name = dataset_name.lower().replace("-", "_")
        self.experiment_id = experiment_id
        self.base_dir = base_dir or PROJECT_ROOT

        self.models_base = self.base_dir / "models" / self.dataset_name / self.experiment_id
        self.metrics_base = self.base_dir / "metrics" / self.dataset_name / self.experiment_id
        self.comparison_dir = self.metrics_base / "comparison"
        self.reports_dir = self.base_dir / "reports" / self.dataset_name / self.experiment_id
        self.logs_dir = self.base_dir / "logs" / self.experiment_id

    def get_model_dir(self, architecture: str) -> Path:
        """Return and create architecture-specific models directory."""
        arch_dir = self.models_base / architecture
        arch_dir.mkdir(parents=True, exist_ok=True)
        return arch_dir

    def get_metrics_dir(self, architecture: str) -> Path:
        """Return and create architecture-specific metrics directory."""
        m_dir = self.metrics_base / architecture
        m_dir.mkdir(parents=True, exist_ok=True)
        return m_dir

    def get_comparison_dir(self) -> Path:
        """Return and create experiment-level comparison directory."""
        self.comparison_dir.mkdir(parents=True, exist_ok=True)
        return self.comparison_dir

    def get_reports_dir(self) -> Path:
        """Return and create reports directory."""
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        return self.reports_dir

    def get_logs_dir(self) -> Path:
        """Return and create logs directory."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        return self.logs_dir

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Calculate SHA-256 checksum of an artifact."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def verify_checkpoint(self, architecture: str, num_classes: int) -> Dict[str, Any]:
        """
        Verify saved model checkpoints according to PRD §11.4:
        - Check best_model.pth exists and > 0 bytes
        - Check last_checkpoint.pth exists
        - Verify model weights can be loaded
        - Verify output shape matches num_classes
        - Verify class_to_index.json and model_config.json exist
        """
        model_dir = self.get_model_dir(architecture)
        best_path = model_dir / "best_model.pth"
        last_path = model_dir / "last_checkpoint.pth"
        config_path = model_dir / "model_config.json"
        c2i_path = model_dir / "class_to_index.json"
        meta_path = model_dir / "model_metadata.json"

        checks = {
            "best_model_exists": best_path.exists() and best_path.stat().st_size > 0,
            "last_checkpoint_exists": last_path.exists() and last_path.stat().st_size > 0,
            "config_exists": config_path.exists(),
            "class_to_index_exists": c2i_path.exists(),
            "metadata_exists": meta_path.exists(),
            "loadable": False,
            "output_dim_match": False,
            "sha256": None,
            "file_size_mb": 0.0,
            "errors": []
        }

        if not checks["best_model_exists"]:
            checks["errors"].append(f"best_model.pth missing or empty in {model_dir}")
            return checks

        checks["sha256"] = self.compute_sha256(best_path)
        checks["file_size_mb"] = round(best_path.stat().st_size / (1024 * 1024), 2)

        # Validate PyTorch loading
        try:
            import torch
            checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
            state_dict = checkpoint.get("model_state_dict", checkpoint)

            # Lazy import to avoid circular dependencies
            from ml.models import build_model
            model = build_model(architecture, num_classes=num_classes, pretrained=False)
            model.load_state_dict(state_dict)
            model.eval()
            checks["loadable"] = True

            # Test forward pass with dummy tensor
            dummy_input = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                out = model(dummy_input)
            if out.shape == (1, num_classes):
                checks["output_dim_match"] = True
            else:
                checks["errors"].append(f"Output shape mismatch: expected (1, {num_classes}), got {out.shape}")
        except Exception as e:
            checks["errors"].append(f"Load/Inference check failed: {str(e)}")

        checks["verified"] = (
            checks["best_model_exists"]
            and checks["config_exists"]
            and checks["class_to_index_exists"]
            and checks["loadable"]
            and checks["output_dim_match"]
        )
        return checks

    def verify_metrics_artifacts(self, architecture: str) -> Dict[str, Any]:
        """
        Verify all mandatory metrics files are generated according to PRD §12.1.
        """
        m_dir = self.get_metrics_dir(architecture)
        required_files = [
            "metrics_summary.json",
            "metrics_summary.csv",
            "classification_report.txt",
            "classification_report.csv",
            "confusion_matrix.csv",
            "confusion_matrix.png",
            "training_history.csv",
            "training_loss.png",
            "validation_loss.png",
            "accuracy_curve.png",
            "precision_recall_f1.png",
            "inference_benchmark.json",
            "evaluation_notes.txt"
        ]

        missing = [f for f in required_files if not (m_dir / f).exists()]
        return {
            "verified": len(missing) == 0,
            "architecture": architecture,
            "metrics_dir": str(m_dir),
            "missing_files": missing,
            "present_files": [f for f in required_files if (m_dir / f).exists()]
        }

