"""
AeroVision AI - Multi-Model Comparison & Experiment Evaluator (Phase B)
Generates side-by-side comparison tables, charts, and best-model recommendations according to PRD §13.
"""

import json
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from services.artifact_manager import ArtifactManager


def generate_experiment_comparison(
    dataset_name: str,
    experiment_id: str,
    architectures: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Collects verified evaluation artifacts for all architectures,
    builds comparison matrices, visualizations, and determines the best model.
    """
    architectures = architectures or ["ResNet50", "VGG16", "EfficientNet-B0"]
    mgr = ArtifactManager(dataset_name, experiment_id)
    comp_dir = mgr.get_comparison_dir()

    records = []
    for arch in architectures:
        m_dir = mgr.get_metrics_dir(arch)
        sum_p = m_dir / "metrics_summary.json"
        hist_p = m_dir / "training_history.csv"

        if sum_p.exists():
            with open(sum_p, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Get total training time from metadata if available
            meta_p = mgr.get_model_dir(arch) / "model_metadata.json"
            train_time = 0.0
            if meta_p.exists():
                with open(meta_p, "r", encoding="utf-8") as f:
                    train_time = json.load(f).get("total_duration_sec", 0.0)

            # Check verification status
            chk = mgr.verify_checkpoint(arch, num_classes=data.get("num_classes", 21))
            is_verified = chk.get("verified", False)

            records.append({
                "architecture": arch,
                "status": "COMPLETED" if is_verified else "UNVERIFIED",
                "accuracy": data.get("accuracy", 0.0),
                "macro_precision": data.get("macro_precision", 0.0),
                "macro_recall": data.get("macro_recall", 0.0),
                "macro_f1": data.get("macro_f1", 0.0),
                "weighted_f1": data.get("weighted_f1", 0.0),
                "training_time_sec": train_time,
                "mean_latency_ms": data.get("inference_mean_latency_ms", 0.0),
                "p95_latency_ms": data.get("inference_p95_latency_ms", 0.0),
                "throughput_fps": data.get("inference_throughput_fps", 0.0),
                "model_size_mb": data.get("model_size_mb", 0.0),
                "verified": is_verified
            })
        else:
            records.append({
                "architecture": arch,
                "status": "NOT AVAILABLE",
                "accuracy": None,
                "macro_precision": None,
                "macro_recall": None,
                "macro_f1": None,
                "weighted_f1": None,
                "training_time_sec": None,
                "mean_latency_ms": None,
                "p95_latency_ms": None,
                "throughput_fps": None,
                "model_size_mb": None,
                "verified": False
            })

    # Save 1. all_models_comparison.json
    with open(comp_dir / "all_models_comparison.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Save 2. all_models_comparison.csv
    with open(comp_dir / "all_models_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        headers = [
            "Metric / Attribute",
            *[r["architecture"] for r in records]
        ]
        writer.writerow(headers)

        rows = [
            ("Status", lambda r: r["status"]),
            ("Accuracy", lambda r: f"{r['accuracy']*100:.2f}%" if r["accuracy"] is not None else "N/A"),
            ("Macro Precision", lambda r: f"{r['macro_precision']*100:.2f}%" if r["macro_precision"] is not None else "N/A"),
            ("Macro Recall", lambda r: f"{r['macro_recall']*100:.2f}%" if r["macro_recall"] is not None else "N/A"),
            ("Macro F1-Score", lambda r: f"{r['macro_f1']*100:.2f}%" if r["macro_f1"] is not None else "N/A"),
            ("Weighted F1-Score", lambda r: f"{r['weighted_f1']*100:.2f}%" if r["weighted_f1"] is not None else "N/A"),
            ("Training Time (s)", lambda r: f"{r['training_time_sec']:.1f}" if r["training_time_sec"] is not None else "N/A"),
            ("Mean Latency (ms)", lambda r: f"{r['mean_latency_ms']:.2f}" if r["mean_latency_ms"] is not None else "N/A"),
            ("p95 Latency (ms)", lambda r: f"{r['p95_latency_ms']:.2f}" if r["p95_latency_ms"] is not None else "N/A"),
            ("Throughput (FPS)", lambda r: f"{r['throughput_fps']:.1f}" if r["throughput_fps"] is not None else "N/A"),
            ("Model Size (MB)", lambda r: f"{r['model_size_mb']:.1f}" if r["model_size_mb"] is not None else "N/A"),
            ("Checkpoint Verified", lambda r: "YES" if r["verified"] else "NO")
        ]
        for label, fn in rows:
            writer.writerow([label, *[fn(r) for r in records]])

    # Best Model Recommendation Logic (PRD §13.3)
    completed = [r for r in records if r["verified"] and r["macro_f1"] is not None]
    if completed:
        best_classification = max(completed, key=lambda x: x["macro_f1"])
        # Edge candidate considers size and fps
        best_deployment = max(completed, key=lambda x: (x["throughput_fps"] / max(x["model_size_mb"], 1.0)))

        recommendation = {
            "selection_rule": "Rank eligible verified models by highest Macro F1-Score; secondary efficiency criteria for edge deployment candidate.",
            "best_classification_model": {
                "architecture": best_classification["architecture"],
                "macro_f1": best_classification["macro_f1"],
                "accuracy": best_classification["accuracy"],
                "reason": f"Achieved highest Macro F1-score ({best_classification['macro_f1']*100:.2f}%) on held-out test data."
            },
            "best_deployment_candidate": {
                "architecture": best_deployment["architecture"],
                "throughput_fps": best_deployment["throughput_fps"],
                "model_size_mb": best_deployment["model_size_mb"],
                "reason": f"Optimized throughput ({best_deployment['throughput_fps']:.1f} FPS) relative to storage footprint ({best_deployment['model_size_mb']:.1f} MB)."
            }
        }
    else:
        recommendation = {
            "selection_rule": "Rank eligible verified models by highest Macro F1-Score.",
            "best_classification_model": None,
            "best_deployment_candidate": None,
            "reason": "No completed and verified models currently available."
        }

    # Save 3. best_model_summary.json
    with open(comp_dir / "best_model_summary.json", "w", encoding="utf-8") as f:
        json.dump(recommendation, f, indent=2)

    # Save 4. all_models_comparison.txt & experiment_summary.txt
    for txt_file in [comp_dir / "all_models_comparison.txt", comp_dir / "experiment_summary.txt"]:
        with open(txt_file, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write(f"AEROVISION AI - EXPERIMENT BENCHMARK COMPARISON\n")
            f.write(f"Dataset: {dataset_name} | Experiment: {experiment_id}\n")
            f.write("=" * 80 + "\n")
            f.write(f"{'Metric':<25} " + " ".join(f"{r['architecture']:<16}" for r in records) + "\n")
            f.write("-" * 80 + "\n")
            for label, fn in rows:
                f.write(f"{label:<25} " + " ".join(f"{fn(r):<16}" for r in records) + "\n")
            f.write("=" * 80 + "\n\n")

            if completed:
                f.write("RECOMMENDED MODELS:\n")
                b_c = recommendation["best_classification_model"]
                b_d = recommendation["best_deployment_candidate"]
                f.write(f"  * Best Classification Model: {b_c['architecture']} (Macro F1: {b_c['macro_f1']*100:.2f}%, Acc: {b_c['accuracy']*100:.2f}%)\n")
                f.write(f"  * Best Edge/Deployment:     {b_d['architecture']} (FPS: {b_d['throughput_fps']:.1f}, Size: {b_d['model_size_mb']:.1f} MB)\n")
            else:
                f.write("No models completed evaluation yet.\n")

    # Generate Comparison Charts
    if completed:
        _generate_comparison_plots(completed, comp_dir)

    return {
        "records": records,
        "recommendation": recommendation,
        "comparison_dir": str(comp_dir)
    }


def _generate_comparison_plots(completed: List[Dict[str, Any]], comp_dir: Path):
    """Plot performance, latency, size, and training time comparison bar charts."""
    archs = [r["architecture"] for r in completed]
    colors = ["#3b82f6", "#10b981", "#8b5cf6"][:len(archs)]

    # 1. Performance comparison
    f1_scores = [r["macro_f1"] * 100 for r in completed]
    acc_scores = [r["accuracy"] * 100 for r in completed]

    x = np.arange(len(archs))
    width = 0.35

    plt.figure(figsize=(7, 4.5))
    plt.bar(x - width/2, acc_scores, width, label="Accuracy (%)", color="#3b82f6")
    plt.bar(x + width/2, f1_scores, width, label="Macro F1 (%)", color="#10b981")
    plt.xticks(x, archs)
    plt.ylabel("Score (%)")
    plt.ylim(0, 105)
    plt.title("Model Classification Performance Comparison", fontsize=11)
    plt.legend()
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(comp_dir / "model_performance_comparison.png", dpi=200)
    plt.close()

    # 2. Training Time
    times = [r["training_time_sec"] for r in completed]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(archs, times, color=colors)
    plt.ylabel("Training Duration (seconds)")
    plt.title("Training Time Comparison", fontsize=11)
    for b in bars:
        yval = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, yval + 1, f"{yval:.1f}s", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(comp_dir / "training_time_comparison.png", dpi=200)
    plt.close()

    # 3. Inference Speed (FPS)
    fps_vals = [r["throughput_fps"] for r in completed]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(archs, fps_vals, color=colors)
    plt.ylabel("Throughput (FPS)")
    plt.title("Inference Speed Comparison (Higher is Better)", fontsize=11)
    for b in bars:
        yval = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, yval + 1, f"{yval:.1f} FPS", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(comp_dir / "inference_speed_comparison.png", dpi=200)
    plt.close()

    # 4. Model Size (MB)
    sizes = [r["model_size_mb"] for r in completed]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(archs, sizes, color=colors)
    plt.ylabel("Model Checkpoint Size (MB)")
    plt.title("Model Size Footprint (Lower is Better)", fontsize=11)
    for b in bars:
        yval = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, yval + 1, f"{yval:.1f} MB", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(comp_dir / "model_size_comparison.png", dpi=200)
    plt.close()

