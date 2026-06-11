import os
import json
import hashlib
from collections import defaultdict
from pathlib import Path

def load_records(filepath: str):
    """Load ImageRecord JSON list from a split file."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

def compute_hash(path: str) -> str:
    """Compute a SHA256 hash of the image file for duplicate detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def audit_dataset(root_dir: str, splits: dict[str, str]):
    """Perform a full audit of the dataset.

    Parameters
    ----------
    root_dir: str
        Project root directory.
    splits: dict
        Mapping of split name to JSON file path (relative to root).
    """
    records_by_split = {}
    hash_to_paths = defaultdict(list)
    patient_to_splits = defaultdict(set)
    for split, rel_path in splits.items():
        path = os.path.join(root_dir, rel_path)
        records = load_records(path)
        records_by_split[split] = records
        for rec in records:
            img_path = os.path.join(root_dir, rec["path"]) if not os.path.isabs(rec["path"]) else rec["path"]
            # Duplicate detection via hash
            h = compute_hash(img_path)
            hash_to_paths[h].append((split, img_path))
            # Patient leakage detection (assumes patient ID stored in "source" field)
            patient_to_splits[rec["source"]].add(split)
    # Report duplicates across the whole dataset
    duplicate_groups = [v for v in hash_to_paths.values() if len(v) > 1]
    print(f"Found {len(duplicate_groups)} groups of duplicate images across splits.")
    # Report patient leakage (same patient in multiple splits)
    leakage = {p: s for p, s in patient_to_splits.items() if len(s) > 1}
    print(f"Found {len(leakage)} patients appearing in multiple splits (potential leakage).")
    # Verify stratified counts
    for split, recs in records_by_split.items():
        total = len(recs)
        healthy = sum(1 for r in recs if r["label"] == 0)
        parkinson = total - healthy
        print(f"{split}: {total} samples (Healthy={healthy}, Parkinson={parkinson})")
    return {
        "duplicates": duplicate_groups,
        "patient_leakage": leakage,
        "records": records_by_split,
    }

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]
    splits = {
        "train": "outputs/cnn_train_records.json",
        "val": "outputs/cnn_val_records.json",
        "test": "outputs/cnn_test_records.json",
    }
    audit_dataset(str(ROOT), splits)
