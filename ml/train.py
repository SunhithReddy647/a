"""
AeroVision AI - Single Architecture Training Engine (Phase B)
Executes supervised transfer learning with Adam optimizer, ReduceLROnPlateau scheduling,
mixed precision (fp16), early stopping, and atomic checkpoint management (PRD §10 & §11).
"""

import os
import sys
import time
import json
import csv
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models import build_model, count_parameters, estimate_model_size_mb
from ml.data import get_dataloaders
from services.artifact_manager import ArtifactManager


class Trainer:
    """
    Manages the complete training lifecycle for a single model job.
    """

    def __init__(
        self,
        architecture: str,
        dataset_name: str,
        experiment_id: str,
        manifest_dir: str,
        epochs: int = 20,
        batch_size: int = 32,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 5,
        device: Optional[str] = None,
        seed: int = 42,
        num_classes: Optional[int] = None,
        class_to_idx: Optional[Dict[str, int]] = None
    ):
        self.architecture = architecture
        self.dataset_name = dataset_name
        self.experiment_id = experiment_id
        self.manifest_dir = Path(manifest_dir).resolve()
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience
        self.seed = seed

        # Device selection
        if device is None:
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load class index
        c2i_path = self.manifest_dir / "class_to_index.json"
        if c2i_path.exists():
            with open(c2i_path, "r", encoding="utf-8") as f:
                self.class_to_idx = json.load(f)
        else:
            self.class_to_idx = class_to_idx or {}
        self.num_classes = num_classes or len(self.class_to_idx)

        # Artifact Manager
        self.artifact_mgr = ArtifactManager(self.dataset_name, self.experiment_id)
        self.model_dir = self.artifact_mgr.get_model_dir(self.architecture)
        self.metrics_dir = self.artifact_mgr.get_metrics_dir(self.architecture)

        # Set seeds
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def train(self, resume_from_last: bool = False) -> Dict[str, Any]:
        """
        Runs the full training loop with checkpointing and metric tracking.
        """
        start_time = time.time()
        print(f"\n[{self.architecture}] Initiating training on {self.dataset_name} ({self.device})...")

        # 1. Build Model
        model = build_model(
            self.architecture,
            num_classes=self.num_classes,
            pretrained=True,
            dropout=0.4
        ).to(self.device)

        # 2. DataLoaders
        loaders = get_dataloaders(str(self.manifest_dir), batch_size=self.batch_size)
        train_loader = loaders["train"]
        val_loader = loaders["val"]

        # 3. Loss, Optimizer, Scheduler, Scaler
        criterion = nn.CrossEntropyLoss()
        optimizer = Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
        use_amp = self.device.startswith("cuda") and torch.cuda.is_available()
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        start_epoch = 1
        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_epoch = 0
        patience_counter = 0
        history = []

        # 4. Optional Resume
        last_ckpt_path = self.model_dir / "last_checkpoint.pth"
        if resume_from_last and last_ckpt_path.exists():
            print(f"[{self.architecture}] Resuming from last checkpoint: {last_ckpt_path}")
            ckpt = torch.load(last_ckpt_path, map_location=self.device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            best_val_acc = ckpt.get("best_val_acc", 0.0)
            best_epoch = ckpt.get("best_epoch", 0)

        # 5. Training Loop
        for epoch in range(start_epoch, self.epochs + 1):
            epoch_start = time.time()
            model.train()
            train_loss_total = 0.0
            train_correct = 0
            train_total = 0

            for images, labels, _ in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()

                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss_total += loss.item() * images.size(0)
                preds = torch.argmax(outputs, dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)

            train_loss = train_loss_total / max(train_total, 1)
            train_acc = train_correct / max(train_total, 1)

            # Validation Pass
            model.eval()
            val_loss_total = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels, _ in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        outputs = model(images)
                        loss = criterion(outputs, labels)

                    val_loss_total += loss.item() * images.size(0)
                    preds = torch.argmax(outputs, dim=1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)

            val_loss = val_loss_total / max(val_total, 1)
            val_acc = val_correct / max(val_total, 1)

            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)
            epoch_duration = time.time() - epoch_start

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "learning_rate": current_lr,
                "epoch_duration_sec": round(epoch_duration, 2)
            }
            history.append(record)

            print(
                f"[{self.architecture}] Epoch {epoch:02d}/{self.epochs:02d} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}% | "
                f"LR: {current_lr:.6f} ({epoch_duration:.1f}s)"
            )

            # Checkpoint Save (Atomic)
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_epoch = epoch
                patience_counter = 0
                self._save_atomic(
                    model.state_dict(),
                    self.model_dir / "best_model.pth"
                )
            else:
                patience_counter += 1

            # Save Last Checkpoint
            last_state = {
                "epoch": epoch,
                "architecture": self.architecture,
                "dataset_name": self.dataset_name,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "config": self._get_config_dict()
            }
            self._save_atomic(last_state, last_ckpt_path)

            # Early Stopping Check
            if patience_counter >= self.early_stopping_patience:
                print(f"[{self.architecture}] Early stopping triggered at epoch {epoch} (Patience: {self.early_stopping_patience}).")
                break

        total_training_time = time.time() - start_time

        # 6. Save Training Artifacts
        self._save_training_artifacts(history, best_epoch, best_val_loss, best_val_acc, total_training_time, model)

        return {
            "architecture": self.architecture,
            "status": "COMPLETED",
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_accuracy": best_val_acc,
            "total_duration_sec": round(total_training_time, 2),
            "model_dir": str(self.model_dir),
            "best_model_path": str(self.model_dir / "best_model.pth")
        }

    def _save_atomic(self, obj: Any, dest_path: Path):
        """Write to temporary file then atomically replace destination file."""
        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(self.model_dir), prefix="tmp_ckpt_")
        os.close(tmp_fd)
        torch.save(obj, tmp_path)
        if os.path.exists(dest_path):
            os.remove(dest_path)
        os.rename(tmp_path, dest_path)

    def _get_config_dict(self) -> Dict[str, Any]:
        return {
            "architecture": self.architecture,
            "dataset": self.dataset_name,
            "experiment_id": self.experiment_id,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.lr,
            "weight_decay": self.weight_decay,
            "early_stopping_patience": self.early_stopping_patience,
            "seed": self.seed,
            "num_classes": self.num_classes,
            "device": self.device,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "head_dropout": 0.4
        }

    def _save_training_artifacts(
        self,
        history: list,
        best_epoch: int,
        best_val_loss: float,
        best_val_acc: float,
        duration: float,
        model: nn.Module
    ):
        """Save config, class_to_index, metadata, history, and README according to PRD §11 & §12."""
        # 1. model_config.json
        with open(self.model_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(self._get_config_dict(), f, indent=2)

        # 2. class_to_index.json
        with open(self.model_dir / "class_to_index.json", "w", encoding="utf-8") as f:
            json.dump(self.class_to_idx, f, indent=2)

        # 3. training_history.csv in both models and metrics directories
        for target_dir in [self.model_dir, self.metrics_dir]:
            with open(target_dir / "training_history.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "epoch", "train_loss", "train_accuracy", "val_loss",
                    "val_accuracy", "learning_rate", "epoch_duration_sec"
                ])
                writer.writeheader()
                writer.writerows(history)

        # 4. model_metadata.json
        params = count_parameters(model)
        size_mb = estimate_model_size_mb(model)
        best_pth = self.model_dir / "best_model.pth"
        actual_file_size_mb = round(best_pth.stat().st_size / (1024 * 1024), 2) if best_pth.exists() else size_mb

        meta = {
            "architecture": self.architecture,
            "dataset_name": self.dataset_name,
            "experiment_id": self.experiment_id,
            "num_classes": self.num_classes,
            "device": self.device,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_accuracy": round(best_val_acc, 4),
            "total_duration_sec": round(duration, 2),
            "parameters": params,
            "file_size_mb": actual_file_size_mb,
            "sha256": ArtifactManager.compute_sha256(best_pth) if best_pth.exists() else None,
            "pytorch_version": torch.__version__,
            "status": "COMPLETED"
        }
        with open(self.model_dir / "model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        # 5. README.txt
        with open(self.model_dir / "README.txt", "w", encoding="utf-8") as f:
            f.write(f"AEROVISION AI - TRAINED MODEL ARTIFACT\n")
            f.write(f"=" * 50 + "\n")
            f.write(f"Architecture:   {self.architecture}\n")
            f.write(f"Dataset:        {self.dataset_name}\n")
            f.write(f"Experiment ID:  {self.experiment_id}\n")
            f.write(f"Best Epoch:     {best_epoch}\n")
            f.write(f"Best Val Acc:   {best_val_acc*100:.2f}%\n")
            f.write(f"File Size:      {actual_file_size_mb} MB\n")
            f.write(f"Checksum:       {meta['sha256']}\n\n")
            f.write(f"How to Load:\n")
            f.write(f"  from ml.models import build_model\n")
            f.write(f"  model = build_model('{self.architecture}', num_classes={self.num_classes}, pretrained=False)\n")
            f.write(f"  model.load_state_dict(torch.load('best_model.pth', map_location='cpu'))\n")
            f.write(f"  model.eval()\n")

