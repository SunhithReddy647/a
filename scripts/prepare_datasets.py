"""
AeroVision AI - Dataset Preparation Pipeline Script (Phase A)
Executes dataset ingestion, validation, deduplication, splitting, and manifest generation
for UC Merced, NWPU-RESISC45, and AID.
"""

import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.dataset_agent import DatasetAgent


def prepare_uc_merced():
    print("\n" + "=" * 60)
    print("PREPARING DATASET: UC Merced Land Use")
    print("=" * 60)
    images_dir = PROJECT_ROOT / "datasets" / "uc_merced" / "UCMerced_LandUse" / "Images"
    output_dir = PROJECT_ROOT / "datasets" / "manifests" / "uc_merced"

    if not images_dir.exists():
        print(f"Error: UC Merced images directory not found at: {images_dir}")
        return False

    agent = DatasetAgent(
        dataset_name="uc_merced",
        images_dir=str(images_dir),
        output_dir=str(output_dir),
        seed=42
    )

    scan = agent.scan_and_validate()
    print(f"Scan complete: {scan['valid_count']} valid images, {scan['corrupted_count']} corrupted.")
    print(f"Exact duplicate groups: {len(scan['exact_duplicate_groups'])}")
    print(f"Perceptual duplicate pairs: {len(scan['perceptual_duplicate_pairs'])}")

    splits = agent.create_stratified_splits(scan, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    verification = agent.verify_split_isolation(splits)
    print(f"Split verification: {'PASSED' if verification['verified'] else 'FAILED'}")

    manifest_paths = agent.save_manifests(
        scan, splits, verification,
        train_ratio=0.70, val_ratio=0.15, test_ratio=0.15
    )
    print("Manifests generated:")
    for k, p in manifest_paths.items():
        print(f"  - {k}: {p}")
    return verification["verified"]


def prepare_nwpu_resisc45(train_ratio: float = 0.20, val_ratio: float = 0.10, test_ratio: float = 0.70):
    """
    Standard NWPU-RESISC45 benchmark split (20% train / 10% val / 70% test as per PRD §8.1)
    """
    print("\n" + "=" * 60)
    print(f"PREPARING DATASET: NWPU-RESISC45 (Train={train_ratio*100:.0f}%, Val={val_ratio*100:.0f}%, Test={test_ratio*100:.0f}%)")
    print("=" * 60)
    images_dir = PROJECT_ROOT / "datasets" / "nwpu_resisc45" / "Images"
    output_dir = PROJECT_ROOT / "datasets" / "manifests" / "nwpu_resisc45"

    if not images_dir.exists():
        print(f"Error: NWPU-RESISC45 images directory not found at: {images_dir}")
        return False

    agent = DatasetAgent(
        dataset_name="nwpu_resisc45",
        images_dir=str(images_dir),
        output_dir=str(output_dir),
        seed=42
    )

    scan = agent.scan_and_validate()
    print(f"Scan complete: {scan['valid_count']} valid images, {scan['corrupted_count']} corrupted.")
    print(f"Exact duplicate groups: {len(scan['exact_duplicate_groups'])}")
    print(f"Perceptual duplicate pairs: {len(scan['perceptual_duplicate_pairs'])}")

    splits = agent.create_stratified_splits(scan, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio)
    verification = agent.verify_split_isolation(splits)
    print(f"Split verification: {'PASSED' if verification['verified'] else 'FAILED'}")

    manifest_paths = agent.save_manifests(
        scan, splits, verification,
        train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )
    print("Manifests generated:")
    for k, p in manifest_paths.items():
        print(f"  - {k}: {p}")
    return verification["verified"]


def prepare_aid(train_ratio: float = 0.70, val_ratio: float = 0.15, test_ratio: float = 0.15):
    """
    Prepare AID (Aerial Image Dataset) - 10,000 images, 30 classes.
    """
    print("\n" + "=" * 60)
    print(f"PREPARING DATASET: AID (Train={train_ratio*100:.0f}%, Val={val_ratio*100:.0f}%, Test={test_ratio*100:.0f}%)")
    print("=" * 60)
    # Check possible candidate locations for AID
    possible_dirs = [
        PROJECT_ROOT / "datasets" / "aid" / "Images",
        PROJECT_ROOT / "datasets" / "aid" / "raw" / "AID",
        PROJECT_ROOT / "datasets" / "aid" / "AID",
        PROJECT_ROOT / "datasets" / "aid"
    ]
    images_dir = None
    for d in possible_dirs:
        if d.exists() and any(x.is_dir() for x in d.iterdir()):
            images_dir = d
            break

    if images_dir is None:
        print("Note: AID image directory not found locally yet.")
        print("AID can be acquired from Hugging Face: 'isaaccorley/aid' (~2.6 GB).")
        return False

    output_dir = PROJECT_ROOT / "datasets" / "manifests" / "aid"
    agent = DatasetAgent(
        dataset_name="aid",
        images_dir=str(images_dir),
        output_dir=str(output_dir),
        seed=42
    )

    scan = agent.scan_and_validate()
    print(f"Scan complete: {scan['valid_count']} valid images, {scan['corrupted_count']} corrupted.")
    print(f"Exact duplicate groups: {len(scan['exact_duplicate_groups'])}")
    print(f"Perceptual duplicate pairs: {len(scan['perceptual_duplicate_pairs'])}")

    splits = agent.create_stratified_splits(scan, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio)
    verification = agent.verify_split_isolation(splits)
    print(f"Split verification: {'PASSED' if verification['verified'] else 'FAILED'}")

    manifest_paths = agent.save_manifests(
        scan, splits, verification,
        train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )
    print("Manifests generated:")
    for k, p in manifest_paths.items():
        print(f"  - {k}: {p}")
    return verification["verified"]


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"

    if target in ("uc_merced", "all"):
        uc_ok = prepare_uc_merced()
        print(f"\nUC Merced Preparation Result: {'SUCCESS' if uc_ok else 'FAILED'}")

    if target in ("nwpu_resisc45", "all"):
        nwpu_ok = prepare_nwpu_resisc45()
        print(f"\nNWPU-RESISC45 Preparation Result: {'SUCCESS' if nwpu_ok else 'FAILED'}")

    if target in ("aid", "all"):
        aid_ok = prepare_aid()
        if aid_ok:
            print(f"\nAID Preparation Result: SUCCESS")
        else:
            print(f"\nAID Preparation Result: PENDING (Dataset archive not yet downloaded locally)")


