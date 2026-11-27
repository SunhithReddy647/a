"""
AeroVision AI - Data Pipelines and Transforms (Phase B)
Implements PyTorch Dataset and DataLoaders using verified manifest CSVs,
applying abstract-aligned augmentations and ImageNet normalization (PRD §1.1 & §9).
"""

import os
import csv
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    split: str,
    input_size: int = 224,
    rotation_deg: float = 30.0,
    brightness: float = 0.2,
    contrast: float = 0.2
) -> transforms.Compose:
    """
    Generate transform pipeline matching PRD §1.1 & §9.
    Training includes:
      - Resizing to 224x224
      - Random horizontal & vertical flipping (orientation invariance)
      - Random rotation (camera-angle invariance)
      - Color jitter: brightness & contrast adjustments (lighting invariance)
      - ImageNet tensor normalization
    Validation and test use strictly deterministic resize and normalization.
    """
    if split.lower() == "train":
        transform_list = [
            transforms.Resize((input_size, input_size)),
            transforms.RandomRotation(degrees=rotation_deg),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=brightness, contrast=contrast),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ]
    else:
        transform_list = [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ]
    return transforms.Compose(transform_list)


class AerialDataset(Dataset):
    """
    PyTorch Dataset loading aerial images from a verified manifest CSV file.
    """

    def __init__(self, manifest_path: str, transform: Optional[transforms.Compose] = None):
        self.manifest_path = Path(manifest_path).resolve()
        self.transform = transform
        self.samples = []

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        # Check if dataset_summary.json is in the same directory to get root images_dir
        summary_path = self.manifest_path.parent / "dataset_summary.json"
        images_base = None
        if summary_path.exists():
            import json
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    s_data = json.load(f)
                    images_base = Path(s_data.get("images_dir", ""))
            except Exception:
                pass

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = Path(row["path"])
                # Resolve full image path
                resolved = None
                if p.is_absolute() and p.exists():
                    resolved = p
                elif images_base and images_base.exists():
                    # Check images_base / row["class_name"] / row["filename"]
                    c1 = images_base / row["class_name"] / row["filename"]
                    if c1.exists():
                        resolved = c1
                    else:
                        c2 = images_base.parent / p
                        if c2.exists():
                            resolved = c2
                if resolved is None:
                    c3 = PROJECT_ROOT / p
                    if c3.exists():
                        resolved = c3

                if resolved is None:
                    # Final fallback: search under datasets/
                    candidates = list((PROJECT_ROOT / "datasets").rglob(row["filename"]))
                    if candidates:
                        resolved = candidates[0]
                    else:
                        resolved = p

                self.samples.append({
                    "path": resolved,
                    "class_name": row["class_name"],
                    "class_index": int(row["class_index"]),
                    "filename": row.get("filename", p.name)
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        item = self.samples[idx]
        image_path = item["path"]

        try:
            with Image.open(image_path) as img:
                img_rgb = img.convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Error reading image file {image_path}: {e}")

        if self.transform is not None:
            tensor = self.transform(img_rgb)
        else:
            tensor = transforms.ToTensor()(img_rgb)

        return tensor, item["class_index"], str(image_path)


def get_dataloaders(
    manifest_dir: str,
    batch_size: int = 32,
    num_workers: int = 0,
    input_size: int = 224,
    pin_memory: bool = True
) -> Dict[str, DataLoader]:
    """
    Builds DataLoaders for train, validation, and test splits from a manifest directory.
    """
    m_dir = Path(manifest_dir).resolve()
    train_manifest = m_dir / "train_manifest.csv"
    val_manifest = m_dir / "validation_manifest.csv"
    test_manifest = m_dir / "test_manifest.csv"

    train_ds = AerialDataset(str(train_manifest), transform=get_transforms("train", input_size))
    val_ds = AerialDataset(str(val_manifest), transform=get_transforms("val", input_size))
    test_ds = AerialDataset(str(test_manifest), transform=get_transforms("test", input_size))

    # Note: On Windows, num_workers=0 is most robust and prevents multi-process spawn deadlocks
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds)
    }


if __name__ == "__main__":
    uc_manifests = PROJECT_ROOT / "datasets" / "manifests" / "uc_merced"
    loaders = get_dataloaders(str(uc_manifests), batch_size=16)
    print(f"DataLoaders created for UC Merced:")
    print(f"  Train samples: {loaders['train_size']}")
    print(f"  Val samples:   {loaders['val_size']}")
    print(f"  Test samples:  {loaders['test_size']}")

    # Test loading one batch
    for images, labels, paths in loaders["train"]:
        print(f"Batch tensor shape: {images.shape}, Labels shape: {labels.shape}")
        break
