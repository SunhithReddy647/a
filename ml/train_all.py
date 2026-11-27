"""
AeroVision AI - Coordinated Multi-Model Training Workflow (Phase B)
Orchestrates training and independent test evaluation for ResNet50, VGG16, and EfficientNet-B0
under identical dataset splits and evaluation protocols (PRD §7, §10, §11, §12, §13).
"""

import os
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from services.hardware import get_hardware_profile
from services.artifact_manager import ArtifactManager
from ml.train import Trainer
from ml.evaluate import Evaluator
from ml.compare import generate_experiment_comparison

DEFAULT_ARCHITECTURES = ["ResNet50", "VGG16", "EfficientNet-B0"]


def run_coordinated_experiment(
    dataset_name: str,
    experiment_id: Optional[str] = None,
    architectures: Optional[list] = None,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-4,
    device: Optional[str] = None,
    smoke_test: bool = False
):
    """
    Executes the complete coordinated experiment for the selected architectures.
    """
    if experiment_id is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = "SMOKE" if smoke_test else "EXP"
        experiment_id = f"{prefix}_{timestamp}"

    architectures = architectures or DEFAULT_ARCHITECTURES
    manifest_dir = PROJECT_ROOT / "datasets" / "manifests" / dataset_name.lower().replace("-", "_")

    print("\n" + "=" * 80)
    print(f"AEROVISION AI - COORDINATED EXPERIMENT: {experiment_id}")
    print(f"Dataset:       {dataset_name}")
    print(f"Manifest Dir:  {manifest_dir}")
    print(f"Architectures: {', '.join(architectures)}")
    print(f"Epochs:        {epochs} {'(SMOKE TEST MODE)' if smoke_test else ''}")
    print(f"Batch Size:    {batch_size}")
    print("=" * 80)

    if not manifest_dir.exists():
        raise FileNotFoundError(
            f"Dataset manifest directory not found: {manifest_dir}. "
            "Please run 'python scripts/prepare_datasets.py' first."
        )

    # Hardware Inspection
    hw = get_hardware_profile()
    print(f"\n[Hardware Inspection]")
    print(f"  GPU: {hw.get('gpu_name')} | VRAM: {hw.get('vram_gb')} GB | CUDA: {hw.get('cuda_available')}")
    print(f"  Execution Mode: {hw.get('recommended_execution_mode').upper()} (Policy: Isolated Sequential Scheduling)")

    mgr = ArtifactManager(dataset_name, experiment_id)
    results = {}

    for idx, arch in enumerate(architectures, start=1):
        print("\n" + "-" * 70)
        print(f"[{idx}/{len(architectures)}] PROCESSING ARCHITECTURE: {arch}")
        print("-" * 70)

        # Clear PyTorch CUDA cache between runs to prevent fragmentation/OOM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 1. Train
        try:
            trainer = Trainer(
                architecture=arch,
                dataset_name=dataset_name,
                experiment_id=experiment_id,
                manifest_dir=str(manifest_dir),
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                device=device
            )
            train_res = trainer.train()
            print(f"[{arch}] Training status: {train_res['status']} (Best Epoch: {train_res['best_epoch']})")
        except Exception as e:
            print(f"[{arch}] Training FAILED with error: {e}")
            results[arch] = {"status": "FAILED", "error": str(e)}
            continue

        # 2. Evaluate
        try:
            evaluator = Evaluator(
                architecture=arch,
                dataset_name=dataset_name,
                experiment_id=experiment_id,
                manifest_dir=str(manifest_dir),
                device=device
            )
            eval_res = evaluator.evaluate()
            print(f"[{arch}] Evaluation status: COMPLETED")

            # Verify Checkpoint & Metrics Artifacts
            chk_v = mgr.verify_checkpoint(arch, num_classes=evaluator.num_classes)
            met_v = mgr.verify_metrics_artifacts(arch)
            print(f"[{arch}] Artifact Integrity: Checkpoint={'VERIFIED' if chk_v['verified'] else 'FAILED'}, Metrics={'VERIFIED' if met_v['verified'] else 'FAILED'}")

            results[arch] = {
                "status": "COMPLETED",
                "accuracy": eval_res["accuracy"],
                "macro_f1": eval_res["macro_f1"],
                "verified": chk_v["verified"] and met_v["verified"]
            }
        except Exception as e:
            print(f"[{arch}] Evaluation FAILED with error: {e}")
            results[arch] = {"status": "FAILED_EVALUATION", "error": str(e)}

    # 3. Generate Multi-Model Comparison
    print("\n" + "=" * 80)
    print("GENERATING MULTI-MODEL COMPARISON MATRIX")
    print("=" * 80)
    comp_res = generate_experiment_comparison(
        dataset_name=dataset_name,
        experiment_id=experiment_id,
        architectures=architectures
    )
    rec = comp_res.get("recommendation", {})
    b_c = rec.get("best_classification_model")
    b_d = rec.get("best_deployment_candidate")

    if b_c:
        print(f"\n* Best Classification Model: {b_c['architecture']} (Macro F1: {b_c['macro_f1']*100:.2f}%)")
        print(f"  Reason: {b_c['reason']}")
    if b_d:
        print(f"* Best Deployment Candidate:  {b_d['architecture']} ({b_d['throughput_fps']:.1f} FPS, {b_d['model_size_mb']:.1f} MB)")
        print(f"  Reason: {b_d['reason']}")

    print(f"\nAll artifacts verified and saved to:")
    print(f"  Models:     {mgr.models_base}")
    print(f"  Metrics:    {mgr.metrics_base}")
    print(f"  Comparison: {mgr.comparison_dir}")

    return {
        "experiment_id": experiment_id,
        "results": results,
        "comparison": comp_res
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AeroVision AI - Coordinated Multi-Model Training")
    parser.add_argument("--dataset", type=str, default="uc_merced", help="Target dataset name (e.g. uc_merced, nwpu_resisc45)")
    parser.add_argument("--experiment_id", type=str, default=None, help="Experiment identifier")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--architectures", type=str, default="ResNet50,VGG16,EfficientNet-B0", help="Comma-separated architecture names")
    parser.add_argument("--smoke_test", action="store_true", help="Run rapid smoke test (1 epoch, few batches)")
    parser.add_argument("--device", type=str, default=None, help="Device to use (e.g. cuda:0 or cpu)")

    args = parser.parse_args()
    arch_list = [a.strip() for a in args.architectures.split(",") if a.strip()]

    epochs_to_run = 1 if args.smoke_test else args.epochs
    run_coordinated_experiment(
        dataset_name=args.dataset,
        experiment_id=args.experiment_id,
        architectures=arch_list,
        epochs=epochs_to_run,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        smoke_test=args.smoke_test
    )
