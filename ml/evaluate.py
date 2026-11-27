"""
AeroVision AI - Independent Test Evaluation Engine (Phase B)
Evaluates trained models on held-out test manifests, produces classification reports,
confusion matrices, training curves, Grad-CAM samples, and inference benchmarks (PRD §12 & §13).
"""

import os
import sys
import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models import build_model
from ml.data import AerialDataset, get_transforms
from ml.metrics import compute_classification_metrics
from ml.benchmark import generate_deployment_report
from ml.gradcam import save_gradcam_visualization
from services.artifact_manager import ArtifactManager


class Evaluator:
    """
    Independent test evaluation engine for verified model artifacts.
    """

    def __init__(
        self,
        architecture: str,
        dataset_name: str,
        experiment_id: str,
        manifest_dir: str,
        device: Optional[str] = None
    ):
        self.architecture = architecture
        self.dataset_name = dataset_name
        self.experiment_id = experiment_id
        self.manifest_dir = Path(manifest_dir).resolve()

        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.artifact_mgr = ArtifactManager(self.dataset_name, self.experiment_id)
        self.model_dir = self.artifact_mgr.get_model_dir(self.architecture)
        self.metrics_dir = self.artifact_mgr.get_metrics_dir(self.architecture)
        self.gradcam_dir = self.metrics_dir / "gradcam_examples"
        self.gradcam_dir.mkdir(parents=True, exist_ok=True)

        # Load class index
        c2i_path = self.model_dir / "class_to_index.json"
        if not c2i_path.exists():
            c2i_path = self.manifest_dir / "class_to_index.json"

        with open(c2i_path, "r", encoding="utf-8") as f:
            self.class_to_idx = json.load(f)
        self.class_names = [k for k, _ in sorted(self.class_to_idx.items(), key=lambda x: x[1])]
        self.num_classes = len(self.class_names)

    def evaluate(self) -> Dict[str, Any]:
        """
        Executes independent test set evaluation and generates all PRD §12 deliverables.
        """
        print(f"\n[{self.architecture}] Running test evaluation on {self.dataset_name}...")
        best_model_path = self.model_dir / "best_model.pth"
        if not best_model_path.exists():
            raise FileNotFoundError(f"Missing best_model.pth in {self.model_dir}")

        # 1. Load Model
        model = build_model(
            self.architecture,
            num_classes=self.num_classes,
            pretrained=False
        ).to(self.device)
        model.load_state_dict(torch.load(best_model_path, map_location=self.device, weights_only=False))
        model.eval()

        # 2. Test DataLoader
        test_manifest = self.manifest_dir / "test_manifest.csv"
        test_dataset = AerialDataset(str(test_manifest), transform=get_transforms("test", 224))
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=32, shuffle=False, num_workers=0
        )

        # 3. Inference on Test Set
        y_true = []
        y_pred = []
        y_probs = []
        sample_paths = []

        with torch.no_grad():
            for images, labels, paths in test_loader:
                images = images.to(self.device)
                logits = model(images)
                probs = F.softmax(logits, dim=1)

                preds = torch.argmax(logits, dim=1).cpu().numpy()
                y_true.extend(labels.numpy().tolist())
                y_pred.extend(preds.tolist())
                y_probs.extend(probs.cpu().numpy().tolist())
                sample_paths.extend(paths)

        y_probs_arr = np.array(y_probs)

        # 4. Compute Metrics
        metrics = compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_probs=y_probs_arr,
            class_names=self.class_names
        )

        # 5. Benchmarking
        benchmarks = generate_deployment_report(
            model=model,
            architecture=self.architecture,
            checkpoint_path=best_model_path,
            device=self.device
        )

        # 6. Save Files
        self._save_metrics_summary(metrics, benchmarks)
        self._save_classification_report(metrics)
        self._save_confusion_matrix(metrics["confusion_matrix"])
        self._save_training_curves()
        self._save_evaluation_notes(metrics, benchmarks)
        self._save_gradcam_samples(model, y_true, y_pred, y_probs_arr, sample_paths)

        print(f"[{self.architecture}] Evaluation complete: Accuracy = {metrics['accuracy']*100:.2f}%, Macro F1 = {metrics['macro_f1']*100:.2f}%")
        return {
            "architecture": self.architecture,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "metrics_dir": str(self.metrics_dir)
        }

    def _save_metrics_summary(self, metrics: Dict[str, Any], benchmarks: Dict[str, Any]):
        """Save metrics_summary.json and metrics_summary.csv."""
        summary = {
            "architecture": self.architecture,
            "dataset": self.dataset_name,
            "experiment_id": self.experiment_id,
            "evaluation_split": "TEST",
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_precision": metrics["weighted_precision"],
            "weighted_recall": metrics["weighted_recall"],
            "weighted_f1": metrics["weighted_f1"],
            "total_test_samples": metrics["total_samples"],
            "correct_predictions": metrics["correct_predictions"],
            "incorrect_predictions": metrics["incorrect_predictions"],
            "low_confidence_predictions": metrics["low_confidence_predictions"],
            "ece": metrics["ece"],
            "inference_mean_latency_ms": benchmarks["benchmark"]["mean_latency_ms"],
            "inference_p95_latency_ms": benchmarks["benchmark"]["p95_latency_ms"],
            "inference_throughput_fps": benchmarks["benchmark"]["throughput_fps"],
            "model_size_mb": benchmarks["model_file_size_mb"],
            "deployment_verdict": benchmarks["deployment_verdict"]
        }

        # JSON
        with open(self.metrics_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # CSV
        with open(self.metrics_dir / "metrics_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric_name", "metric_value", "unit"])
            for k, v in summary.items():
                unit = "%" if "accuracy" in k or "f1" in k or "precision" in k or "recall" in k else ""
                if "latency" in k:
                    unit = "ms"
                elif "fps" in k:
                    unit = "frames/sec"
                elif "size" in k:
                    unit = "MB"
                writer.writerow([k, v, unit])

        # Benchmark standalone JSON
        with open(self.metrics_dir / "inference_benchmark.json", "w", encoding="utf-8") as f:
            json.dump(benchmarks, f, indent=2)

    def _save_classification_report(self, metrics: Dict[str, Any]):
        """Save classification_report.csv and classification_report.txt."""
        # CSV
        with open(self.metrics_dir / "classification_report.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_index", "class_name", "precision", "recall", "f1_score", "support"])
            for item in metrics["per_class_metrics"]:
                writer.writerow([
                    item["class_index"], item["class_name"],
                    round(item["precision"], 4), round(item["recall"], 4),
                    round(item["f1_score"], 4), item["support"]
                ])
            # Macro and Weighted rows
            writer.writerow([])
            writer.writerow(["macro_avg", "Macro Average", round(metrics["macro_precision"], 4), round(metrics["macro_recall"], 4), round(metrics["macro_f1"], 4), metrics["total_samples"]])
            writer.writerow(["weighted_avg", "Weighted Average", round(metrics["weighted_precision"], 4), round(metrics["weighted_recall"], 4), round(metrics["weighted_f1"], 4), metrics["total_samples"]])

        # TXT
        with open(self.metrics_dir / "classification_report.txt", "w", encoding="utf-8") as f:
            f.write(f"AEROVISION AI - CLASSIFICATION REPORT\n")
            f.write(f"Architecture: {self.architecture} | Dataset: {self.dataset_name} | Split: TEST\n")
            f.write("=" * 70 + "\n")
            f.write(f"{'Class':<25} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<8}\n")
            f.write("-" * 70 + "\n")
            for item in metrics["per_class_metrics"]:
                f.write(f"{item['class_name']:<25} {item['precision']*100:>8.2f}% {item['recall']*100:>8.2f}% {item['f1_score']*100:>8.2f}% {item['support']:>8}\n")
            f.write("-" * 70 + "\n")
            f.write(f"{'Macro Average':<25} {metrics['macro_precision']*100:>8.2f}% {metrics['macro_recall']*100:>8.2f}% {metrics['macro_f1']*100:>8.2f}% {metrics['total_samples']:>8}\n")
            f.write(f"{'Weighted Average':<25} {metrics['weighted_precision']*100:>8.2f}% {metrics['weighted_recall']*100:>8.2f}% {metrics['weighted_f1']*100:>8.2f}% {metrics['total_samples']:>8}\n")
            f.write("=" * 70 + "\n")

    def _save_confusion_matrix(self, cm_matrix: List[List[int]]):
        """Save confusion_matrix.csv and confusion_matrix.png."""
        cm_arr = np.array(cm_matrix)

        # CSV
        with open(self.metrics_dir / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([""] + self.class_names)
            for i, row in enumerate(cm_matrix):
                writer.writerow([self.class_names[i]] + row)

        # PNG Visualization
        plt.figure(figsize=(10, 8))
        plt.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
        plt.title(f"Confusion Matrix - {self.architecture} ({self.dataset_name})", fontsize=12, pad=12)
        plt.colorbar()

        tick_marks = np.arange(len(self.class_names))
        plt.xticks(tick_marks, self.class_names, rotation=90, fontsize=8)
        plt.yticks(tick_marks, self.class_names, fontsize=8)
        plt.ylabel("True Label", fontsize=10)
        plt.xlabel("Predicted Label", fontsize=10)
        plt.tight_layout()
        plt.savefig(self.metrics_dir / "confusion_matrix.png", dpi=200)
        plt.close()

    def _save_training_curves(self):
        """Plot loss curves, accuracy curve, and metrics charts from training_history.csv."""
        hist_path = self.metrics_dir / "training_history.csv"
        if not hist_path.exists():
            return

        epochs, tr_loss, val_loss, tr_acc, val_acc = [], [], [], [], []
        with open(hist_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                epochs.append(int(r["epoch"]))
                tr_loss.append(float(r["train_loss"]))
                val_loss.append(float(r["val_loss"]))
                tr_acc.append(float(r["train_accuracy"]) * 100)
                val_acc.append(float(r["val_accuracy"]) * 100)

        # 1. Training & Validation Loss
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, tr_loss, label="Training Loss", color="#2563eb", linewidth=2)
        plt.plot(epochs, val_loss, label="Validation Loss", color="#dc2626", linewidth=2, linestyle="--")
        plt.title(f"Loss Curves - {self.architecture}", fontsize=11)
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.legend()
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(self.metrics_dir / "training_loss.png", dpi=200)
        plt.savefig(self.metrics_dir / "validation_loss.png", dpi=200)
        plt.close()

        # 2. Accuracy Curve
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, tr_acc, label="Training Accuracy", color="#16a34a", linewidth=2)
        plt.plot(epochs, val_acc, label="Validation Accuracy", color="#9333ea", linewidth=2, linestyle="--")
        plt.title(f"Accuracy Curves - {self.architecture}", fontsize=11)
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.legend()
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(self.metrics_dir / "accuracy_curve.png", dpi=200)
        plt.close()

        # 3. Precision Recall F1 Comparison bar
        # Read from metrics_summary.json
        sum_p = self.metrics_dir / "metrics_summary.json"
        if sum_p.exists():
            with open(sum_p, "r", encoding="utf-8") as f:
                s_data = json.load(f)
            names = ["Macro Precision", "Macro Recall", "Macro F1", "Accuracy"]
            vals = [
                s_data["macro_precision"] * 100,
                s_data["macro_recall"] * 100,
                s_data["macro_f1"] * 100,
                s_data["accuracy"] * 100
            ]
            plt.figure(figsize=(6, 4))
            bars = plt.bar(names, vals, color=["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b"])
            plt.ylim(0, 105)
            plt.ylabel("Score (%)")
            plt.title(f"Evaluation Metrics - {self.architecture}", fontsize=11)
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width() / 2, yval + 1, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9)
            plt.tight_layout()
            plt.savefig(self.metrics_dir / "precision_recall_f1.png", dpi=200)
            plt.close()

    def _save_evaluation_notes(self, metrics: Dict[str, Any], benchmarks: Dict[str, Any]):
        """Save human-readable evaluation notes matching PRD §12.5."""
        p = self.metrics_dir / "evaluation_notes.txt"
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"AEROVISION AI — MODEL EVALUATION\n")
            f.write(f"Experiment: {self.experiment_id}\n")
            f.write(f"Dataset: {self.dataset_name}\n")
            f.write(f"Architecture: {self.architecture}\n")
            f.write(f"Evaluation split: TEST\n")
            f.write(f"Status: COMPLETED\n\n")

            f.write(f"ACCURACY\n")
            f.write(f"Accuracy: {metrics['accuracy']*100:.2f}%\n\n")

            f.write(f"PRECISION / RECALL / F1\n")
            f.write(f"Macro Precision: {metrics['macro_precision']*100:.2f}%\n")
            f.write(f"Macro Recall: {metrics['macro_recall']*100:.2f}%\n")
            f.write(f"Macro F1-score: {metrics['macro_f1']*100:.2f}%\n\n")

            f.write(f"Weighted Precision: {metrics['weighted_precision']*100:.2f}%\n")
            f.write(f"Weighted Recall: {metrics['weighted_recall']*100:.2f}%\n")
            f.write(f"Weighted F1-score: {metrics['weighted_f1']*100:.2f}%\n\n")

            b = benchmarks["benchmark"]
            f.write(f"INFERENCE\n")
            f.write(f"Mean Latency: {b['mean_latency_ms']} ms/image\n")
            f.write(f"p95 Latency: {b['p95_latency_ms']} ms/image\n")
            f.write(f"Throughput: {b['throughput_fps']} images/second\n\n")

            f.write(f"MODEL\n")
            f.write(f"Model File: models/{self.dataset_name}/{self.experiment_id}/{self.architecture}/best_model.pth\n")
            f.write(f"Model Size: {benchmarks['model_file_size_mb']} MB\n\n")

            f.write(f"NOTE\n")
            f.write(f"All values populated from the verified test evaluation run.\n")

    def _save_gradcam_samples(
        self,
        model: torch.nn.Module,
        y_true: List[int],
        y_pred: List[int],
        y_probs: np.ndarray,
        sample_paths: List[str]
    ):
        """Save selected correctly and incorrectly classified Grad-CAM examples."""
        correct_indices = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]]
        incorrect_indices = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]

        selected = correct_indices[:3] + incorrect_indices[:3]
        for idx in selected:
            img_path = sample_paths[idx]
            true_cls = self.class_names[y_true[idx]]
            pred_cls = self.class_names[y_pred[idx]]
            conf = float(y_probs[idx][y_pred[idx]])

            tag = "correct" if y_true[idx] == y_pred[idx] else "misclassified"
            out_filename = f"gradcam_{tag}_{Path(img_path).stem}_{pred_cls}_{conf*100:.0f}pct.png"
            out_path = self.gradcam_dir / out_filename

            try:
                save_gradcam_visualization(
                    model=model,
                    architecture=self.architecture,
                    image_path=img_path,
                    output_path=str(out_path),
                    device=self.device
                )
            except Exception as e:
                print(f"[{self.architecture}] Warning: Grad-CAM generation failed for {img_path}: {e}")

