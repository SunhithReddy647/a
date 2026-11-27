"""
AeroVision AI - Dataset Intelligence Agent (Phase A)
Inspects class-folder datasets, detects corruptions and duplicates,
creates reproducible stratified splits with zero data leakage, and outputs
standardized dataset manifests.
"""

import os
import json
import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any
import numpy as np
from PIL import Image

VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}


def compute_md5(file_path: str, chunk_size: int = 65536) -> str:
    """Compute MD5 checksum for exact duplicate detection."""
    md5 = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            md5.update(chunk)
    return md5.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute difference hash (dHash) for perceptual duplicate detection."""
    gray = image.convert('L').resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return sum(2 ** i for i, v in enumerate(diff.flatten()) if v)


def hamming_distance(h1: int, h2: int) -> int:
    """Calculate Hamming distance between two 64-bit hashes."""
    return bin(h1 ^ h2).count('1')


class DatasetAgent:
    """
    Dataset Intelligence Agent responsible for:
    - Scanning and validating image directories
    - Detecting corrupted images
    - Identifying exact and perceptual duplicates
    - Creating stratified train/validation/test splits
    - Verifying split isolation and zero data leakage
    - Generating all required manifest artifacts
    """

    def __init__(self, dataset_name: str, images_dir: str, output_dir: str, seed: int = 42):
        self.dataset_name = dataset_name
        self.images_dir = Path(images_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.seed = seed
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def scan_and_validate(self, use_cache: bool = True) -> Dict[str, Any]:
        """Scan dataset directory, validate images, detect corruptions and hashes."""
        cache_file = self.output_dir / "scan_cache.json"
        if use_cache and cache_file.exists():
            print(f"[{self.dataset_name}] Loading cached scan results from: {cache_file}")
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

        print(f"[{self.dataset_name}] Scanning image files in: {self.images_dir}")
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Image directory does not exist: {self.images_dir}")

        class_dirs = sorted([d for d in self.images_dir.iterdir() if d.is_dir()])
        if not class_dirs:
            raise ValueError(f"No class subdirectories found in: {self.images_dir}")

        classes = [d.name for d in class_dirs]
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

        valid_records = []
        corrupted_records = []
        md5_map: Dict[str, List[Dict[str, Any]]] = {}
        dhash_list: List[Tuple[int, Dict[str, Any]]] = []

        total_scanned = 0
        for cls_dir in class_dirs:
            cls_name = cls_dir.name
            cls_idx = class_to_idx[cls_name]

            for file_path in sorted(cls_dir.iterdir()):
                if file_path.suffix.lower() not in VALID_EXTENSIONS:
                    continue

                total_scanned += 1
                rel_path = file_path.relative_to(self.images_dir.parent).as_posix()

                # Integrity & Dimension Check
                try:
                    with Image.open(file_path) as img:
                        img.verify()  # Fast check for format integrity
                    with Image.open(file_path) as img:
                        width, height = img.size
                        channels = len(img.getbands())
                        d_hash = compute_dhash(img)

                    md5_val = compute_md5(str(file_path))
                    file_size = file_path.stat().st_size

                    record = {
                        "path": rel_path,
                        "abs_path": str(file_path),
                        "filename": file_path.name,
                        "class_name": cls_name,
                        "class_index": cls_idx,
                        "width": width,
                        "height": height,
                        "channels": channels,
                        "file_size": file_size,
                        "md5": md5_val,
                        "dhash": d_hash,
                    }
                    valid_records.append(record)

                    # Group for exact duplicate check
                    if md5_val not in md5_map:
                        md5_map[md5_val] = []
                    md5_map[md5_val].append(record)

                    dhash_list.append((d_hash, record))

                except Exception as e:
                    corrupted_records.append({
                        "path": rel_path,
                        "filename": file_path.name,
                        "class_name": cls_name,
                        "error": str(e)
                    })

        # Identify Exact Duplicates
        exact_duplicates = [group for group in md5_map.values() if len(group) > 1]

        # Identify Perceptual Duplicates (Hamming distance <= 2)
        perceptual_pairs = []
        n_items = len(dhash_list)
        # Note: if n_items is very large (e.g. 30k+), pairwise comparison can be accelerated
        # For datasets up to 10k, full pairwise check or class-level check is very fast
        if n_items <= 5000:
            for i in range(n_items):
                h1, r1 = dhash_list[i]
                for j in range(i + 1, n_items):
                    h2, r2 = dhash_list[j]
                    if hamming_distance(h1, h2) <= 2:
                        perceptual_pairs.append({
                            "image1": r1["path"],
                            "image2": r2["path"],
                            "class1": r1["class_name"],
                            "class2": r2["class_name"],
                            "hamming_dist": hamming_distance(h1, h2)
                        })
        else:
            # Within-class perceptual check for large datasets to keep runtime responsive
            by_class: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
            for item in dhash_list:
                by_class.setdefault(item[1]["class_name"], []).append(item)
            for cname, items in by_class.items():
                for i in range(len(items)):
                    h1, r1 = items[i]
                    for j in range(i + 1, len(items)):
                        h2, r2 = items[j]
                        if hamming_distance(h1, h2) <= 2:
                            perceptual_pairs.append({
                                "image1": r1["path"],
                                "image2": r2["path"],
                                "class1": r1["class_name"],
                                "class2": r2["class_name"],
                                "hamming_dist": hamming_distance(h1, h2)
                            })

        scan_result = {
            "dataset_name": self.dataset_name,
            "classes": classes,
            "class_to_idx": class_to_idx,
            "total_scanned": total_scanned,
            "valid_count": len(valid_records),
            "corrupted_count": len(corrupted_records),
            "corrupted_records": corrupted_records,
            "exact_duplicate_groups": exact_duplicates,
            "perceptual_duplicate_pairs": perceptual_pairs,
            "valid_records": valid_records
        }
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(scan_result, f)
        return scan_result

    def create_stratified_splits(
        self,
        scan_result: Dict[str, Any],
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Create reproducible, stratified splits ensuring exact and perceptual duplicate
        groups are kept strictly within the same partition to guarantee zero data leakage.
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-4, "Ratios must sum to 1.0"
        np.random.seed(self.seed)

        valid_records = scan_result["valid_records"]

        # Build union-find / adjacency map for duplicate grouping
        # Every record gets a group key. Items with identical MD5 get the same group key.
        md5_to_group: Dict[str, str] = {}
        for grp in scan_result["exact_duplicate_groups"]:
            primary_id = grp[0]["path"]
            for item in grp:
                md5_to_group[item["md5"]] = primary_id

        # Also group perceptual duplicate pairs into the same group
        pair_adj: Dict[str, Set[str]] = {}
        for p in scan_result["perceptual_duplicate_pairs"]:
            pair_adj.setdefault(p["image1"], set()).add(p["image2"])
            pair_adj.setdefault(p["image2"], set()).add(p["image1"])

        # Connected components for groups
        assigned_group: Dict[str, str] = {}
        for r in valid_records:
            p = r["path"]
            if p in assigned_group:
                continue
            # BFS / DFS
            comp = set()
            queue = [p]
            comp.add(p)
            while queue:
                curr = queue.pop(0)
                # Check md5 matches
                for m_item in scan_result["exact_duplicate_groups"]:
                    if any(x["path"] == curr for x in m_item):
                        for x in m_item:
                            if x["path"] not in comp:
                                comp.add(x["path"])
                                queue.append(x["path"])
                # Check pair_adj
                for neighbor in pair_adj.get(curr, []):
                    if neighbor not in comp:
                        comp.add(neighbor)
                        queue.append(neighbor)
            root_id = sorted(comp)[0]
            for member in comp:
                assigned_group[member] = root_id

        # Group records by class and then by cluster
        by_class: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for r in valid_records:
            c = r["class_name"]
            grp_id = assigned_group.get(r["path"], r["path"])
            by_class.setdefault(c, {}).setdefault(grp_id, []).append(r)

        train_set, val_set, test_set = [], [], []

        for cls_name, cluster_dict in by_class.items():
            # Sort cluster IDs for deterministic behavior
            cluster_ids = sorted(cluster_dict.keys())
            np.random.shuffle(cluster_ids)

            total_items = sum(len(items) for items in cluster_dict.values())
            target_train = int(total_items * train_ratio)
            target_val = int(total_items * val_ratio)

            curr_train_count = 0
            curr_val_count = 0

            for cid in cluster_ids:
                items = cluster_dict[cid]
                n_items = len(items)

                if curr_train_count + n_items <= target_train or (curr_train_count < target_train and curr_val_count >= target_val):
                    for it in items:
                        r = dict(it)
                        r["split"] = "train"
                        train_set.append(r)
                    curr_train_count += n_items
                elif curr_val_count + n_items <= target_val:
                    for it in items:
                        r = dict(it)
                        r["split"] = "val"
                        val_set.append(r)
                    curr_val_count += n_items
                else:
                    for it in items:
                        r = dict(it)
                        r["split"] = "test"
                        test_set.append(r)

        return {"train": train_set, "val": val_set, "test": test_set}

    def verify_split_isolation(self, splits: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        Rigorous data leakage check:
        - Check filename/path intersection
        - Check MD5 hash intersection
        """
        train_paths = {r["path"] for r in splits["train"]}
        val_paths = {r["path"] for r in splits["val"]}
        test_paths = {r["path"] for r in splits["test"]}

        train_md5s = {r["md5"] for r in splits["train"]}
        val_md5s = {r["md5"] for r in splits["val"]}
        test_md5s = {r["md5"] for r in splits["test"]}

        path_leaks = {
            "train_val": list(train_paths & val_paths),
            "train_test": list(train_paths & test_paths),
            "val_test": list(val_paths & test_paths),
        }
        md5_leaks = {
            "train_val": list(train_md5s & val_md5s),
            "train_test": list(train_md5s & test_md5s),
            "val_test": list(val_md5s & test_md5s),
        }

        has_leak = any(path_leaks.values()) or any(md5_leaks.values())
        return {
            "verified": not has_leak,
            "path_leakage": path_leaks,
            "md5_leakage": md5_leaks,
            "train_count": len(splits["train"]),
            "val_count": len(splits["val"]),
            "test_count": len(splits["test"]),
            "total_count": len(splits["train"]) + len(splits["val"]) + len(splits["test"])
        }

    def save_manifests(
        self,
        scan_result: Dict[str, Any],
        splits: Dict[str, List[Dict[str, Any]]],
        verification: Dict[str, Any],
        train_ratio: float,
        val_ratio: float,
        test_ratio: float
    ) -> Dict[str, str]:
        """Save all 9 required manifest files into the output directory."""
        saved_paths = {}

        # 1. class_to_index.json
        p_c2i = self.output_dir / "class_to_index.json"
        with open(p_c2i, "w", encoding="utf-8") as f:
            json.dump(scan_result["class_to_idx"], f, indent=2)
        saved_paths["class_to_index"] = str(p_c2i)

        # 2. class_distribution.csv
        p_dist = self.output_dir / "class_distribution.csv"
        class_counts = {}
        for r in scan_result["valid_records"]:
            class_counts[r["class_name"]] = class_counts.get(r["class_name"], 0) + 1

        split_counts: Dict[str, Dict[str, int]] = {}
        for sname in ["train", "val", "test"]:
            split_counts[sname] = {}
            for r in splits[sname]:
                split_counts[sname][r["class_name"]] = split_counts[sname].get(r["class_name"], 0) + 1

        with open(p_dist, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_index", "class_name", "total_count", "train_count", "val_count", "test_count"])
            for cls_name, cls_idx in scan_result["class_to_idx"].items():
                writer.writerow([
                    cls_idx,
                    cls_name,
                    class_counts.get(cls_name, 0),
                    split_counts["train"].get(cls_name, 0),
                    split_counts["val"].get(cls_name, 0),
                    split_counts["test"].get(cls_name, 0)
                ])
        saved_paths["class_distribution"] = str(p_dist)

        # 3, 4, 5. Split manifests CSVs
        for sname, filename in [
            ("train", "train_manifest.csv"),
            ("val", "validation_manifest.csv"),
            ("test", "test_manifest.csv")
        ]:
            p_split = self.output_dir / filename
            with open(p_split, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["path", "filename", "class_name", "class_index", "width", "height", "channels", "file_size", "md5"])
                for r in splits[sname]:
                    writer.writerow([
                        r["path"], r["filename"], r["class_name"], r["class_index"],
                        r["width"], r["height"], r["channels"], r["file_size"], r["md5"]
                    ])
            saved_paths[sname + "_manifest"] = str(p_split)

        # 6. duplicate_groups.csv
        p_dups = self.output_dir / "duplicate_groups.csv"
        with open(p_dups, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["group_type", "identifier", "image1", "image2", "details"])
            for idx, grp in enumerate(scan_result["exact_duplicate_groups"]):
                paths = [item["path"] for item in grp]
                writer.writerow(["exact_md5", grp[0]["md5"], paths[0], ", ".join(paths[1:]), f"{len(paths)} exact identical copies"])
            for pair in scan_result["perceptual_duplicate_pairs"]:
                writer.writerow(["perceptual_dhash", f"dist_{pair['hamming_dist']}", pair["image1"], pair["image2"], f"Hamming dist {pair['hamming_dist']}"])
        saved_paths["duplicate_groups"] = str(p_dups)

        # 7. split_verification.json
        p_ver = self.output_dir / "split_verification.json"
        with open(p_ver, "w", encoding="utf-8") as f:
            json.dump({
                "dataset_name": self.dataset_name,
                "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
                "random_seed": self.seed,
                "verification_result": verification
            }, f, indent=2)
        saved_paths["split_verification"] = str(p_ver)

        # 8. dataset_summary.json
        p_sum = self.output_dir / "dataset_summary.json"
        summary_data = {
            "dataset_name": self.dataset_name,
            "images_dir": str(self.images_dir),
            "num_classes": len(scan_result["classes"]),
            "classes": scan_result["classes"],
            "total_images": scan_result["total_scanned"],
            "valid_images": scan_result["valid_count"],
            "corrupted_images": scan_result["corrupted_count"],
            "exact_duplicate_groups": len(scan_result["exact_duplicate_groups"]),
            "perceptual_duplicate_pairs": len(scan_result["perceptual_duplicate_pairs"]),
            "split_counts": {
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"])
            },
            "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            "leakage_verified": verification["verified"],
            "random_seed": self.seed
        }
        with open(p_sum, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2)
        saved_paths["dataset_summary"] = str(p_sum)

        # 9. data_quality_report.txt
        p_rep = self.output_dir / "data_quality_report.txt"
        with open(p_rep, "w", encoding="utf-8") as f:
            f.write(f"====================================================\n")
            f.write(f"AEROVISION AI - DATASET VALIDATION REPORT\n")
            f.write(f"====================================================\n")
            f.write(f"Dataset Name:         {self.dataset_name}\n")
            f.write(f"Source Directory:     {self.images_dir}\n")
            f.write(f"Total Images Found:   {scan_result['total_scanned']}\n")
            f.write(f"Valid Images:         {scan_result['valid_count']}\n")
            f.write(f"Corrupted Images:     {scan_result['corrupted_count']}\n")
            f.write(f"Number of Classes:    {len(scan_result['classes'])}\n")
            f.write(f"Exact Duplicates:     {len(scan_result['exact_duplicate_groups'])} groups\n")
            f.write(f"Perceptual Duplicates:{len(scan_result['perceptual_duplicate_pairs'])} pairs\n")
            f.write(f"\nSPLIT PARTITIONING (Seed: {self.seed})\n")
            f.write(f"  Train:      {len(splits['train'])} ({train_ratio*100:.1f}%)\n")
            f.write(f"  Validation: {len(splits['val'])} ({val_ratio*100:.1f}%)\n")
            f.write(f"  Test:       {len(splits['test'])} ({test_ratio*100:.1f}%)\n")
            f.write(f"  Leakage Check: {'PASSED (Zero Overlap)' if verification['verified'] else 'FAILED'}\n")
            f.write(f"\nCLASS BREAKDOWN:\n")
            for cls_name, cls_idx in scan_result["class_to_idx"].items():
                tot = class_counts.get(cls_name, 0)
                tr = split_counts["train"].get(cls_name, 0)
                va = split_counts["val"].get(cls_name, 0)
                te = split_counts["test"].get(cls_name, 0)
                f.write(f"  [{cls_idx:02d}] {cls_name:<25}: Total={tot:<4} Train={tr:<4} Val={va:<4} Test={te:<4}\n")
            f.write(f"====================================================\n")
        saved_paths["data_quality_report"] = str(p_rep)

        return saved_paths

