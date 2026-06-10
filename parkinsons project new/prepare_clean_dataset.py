import os
import re
import csv
import json
import shutil
import numpy as np
from collections import defaultdict
from PIL import Image
import imagehash

ROOT = os.path.abspath(os.path.dirname(__file__))
DATASET_ROOT = os.path.join(ROOT, "dataset", "spiral", "all")
CLEAN_ROOT = os.path.join(ROOT, "datasets", "spiral_clean")
OUTPUT_MANIFEST = os.path.join(ROOT, "outputs", "spiral_clean_manifest.csv")
TRAIN_RECORDS_PATH = os.path.join(ROOT, "outputs", "cnn_train_records.json")
VAL_RECORDS_PATH = os.path.join(ROOT, "outputs", "cnn_val_records.json")
TEST_RECORDS_PATH = os.path.join(ROOT, "outputs", "cnn_test_records.json")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NEAR_DUP_HAMMING = 5
RANDOM_STATE = 42

class ImageRecord:
    def __init__(self, path, filename, class_name, label, source):
        self.path = path
        self.filename = filename
        self.class_name = class_name
        self.label = label
        self.source = source
        self.phash = ""

def classify_source(filename):
    if re.match(r"Healthy\d+", filename, re.IGNORECASE):
        return "Healthy_Numeric_PNG"
    if re.match(r"Parkinson\d+", filename, re.IGNORECASE):
        return "Parkinson_Numeric_PNG"
    if re.match(r"circA-P", filename, re.IGNORECASE):
        return "circA-P_JPG"
    if re.match(r"spiralA-P", filename, re.IGNORECASE):
        return "spiralA-P_JPG"
    if re.match(r"mea\d+-[HP]", filename, re.IGNORECASE):
        return "mea_scan_JPG"
    if re.match(r"sp\d+-[HP]", filename, re.IGNORECASE):
        return "sp_scan_JPG"
    if re.match(r"IMG_20251129", filename, re.IGNORECASE):
        return "IMG_20251129_phone_JPG"
    if re.match(r"V02HE", filename, re.IGNORECASE):
        return "V02HE_JPG"
    return "other"

def collect_original_images():
    records = []
    for class_name in ("healthy", "parkinson"):
        class_dir = os.path.join(DATASET_ROOT, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Missing directory: {class_dir}")
        for filename in sorted(os.listdir(class_dir)):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            path = os.path.join(class_dir, filename)
            label = 0 if class_name == "healthy" else 1
            source = classify_source(filename)
            records.append(ImageRecord(path, filename, class_name, label, source))
    return records

def find_cross_class_duplicates(records):
    print("Computing perceptual hashes...")
    for idx, r in enumerate(records):
        with Image.open(r.path) as img:
            r.phash = str(imagehash.phash(img))
        if (idx + 1) % 500 == 0 or (idx + 1) == len(records):
            print(f"  Hashed {idx + 1}/{len(records)} images...")

    buckets = defaultdict(list)
    for r in records:
        buckets[r.phash[:4]].append(r)

    pairs = []
    seen_pairs = set()
    for bucket in buckets.values():
        if len(bucket) < 2:
            continue
        for i, left in enumerate(bucket):
            left_hash = imagehash.hex_to_hash(left.phash)
            for right in bucket[i + 1:]:
                distance = left_hash - imagehash.hex_to_hash(right.phash)
                if distance <= NEAR_DUP_HAMMING:
                    key = tuple(sorted((left.path, right.path)))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        pairs.append((left, right, distance))

    cross_class_pairs = [p for p in pairs if p[0].class_name != p[1].class_name]
    print(f"Total near-duplicate pairs (phash distance <= {NEAR_DUP_HAMMING}): {len(pairs)}")
    print(f"Cross-class near-duplicate pairs: {len(cross_class_pairs)}")

    duplicate_paths = set()
    for left, right, dist in cross_class_pairs:
        duplicate_paths.add(left.path)
        duplicate_paths.add(right.path)

    return duplicate_paths, len(cross_class_pairs)

def build_cleaned_dataset(records, duplicate_paths):
    # Ensure clean root directories exist
    shutil.rmtree(CLEAN_ROOT, ignore_errors=True)
    os.makedirs(os.path.join(CLEAN_ROOT, "healthy"), exist_ok=True)
    os.makedirs(os.path.join(CLEAN_ROOT, "parkinson"), exist_ok=True)

    kept_records = []
    for r in records:
        if r.path in duplicate_paths:
            continue
        new_path = os.path.join(CLEAN_ROOT, r.class_name, r.filename)
        shutil.copy2(r.path, new_path)
        
        # Keep track of the record with its new clean path
        r.path = new_path
        kept_records.append(r)

    print(f"Copied {len(kept_records)} kept images to {CLEAN_ROOT}")
    return kept_records

def save_csv_manifest(records):
    os.makedirs(os.path.dirname(OUTPUT_MANIFEST), exist_ok=True)
    with open(OUTPUT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label", "source"])
        for r in records:
            # Save relative path from project root
            rel_path = os.path.relpath(r.path, ROOT)
            writer.writerow([rel_path.replace("\\", "/"), r.class_name, r.source])
    print(f"Generated manifest at: {OUTPUT_MANIFEST}")

def create_splits(records):
    # Group by source and label
    groups = defaultdict(list)
    for r in records:
        groups[(r.source, r.label)].append(r)

    train_records = []
    val_records = []
    test_records = []

    # Use a seeded Generator so shuffle is actually in-place (np.random.shuffle
    # returns None and was previously a no-op on the sorted list)
    rng = np.random.default_rng(RANDOM_STATE)

    for (source, label), group in sorted(groups.items()):
        # Sort first for reproducibility, then shuffle within the RNG
        group = sorted(group, key=lambda x: x.path)
        rng.shuffle(group)
        n = len(group)
        n_train = int(np.floor(0.70 * n))
        n_val = int(np.floor(0.15 * n))
        n_test = n - n_train - n_val

        assert n_train + n_val + n_test == n

        train_records.extend(group[:n_train])
        val_records.extend(group[n_train:n_train + n_val])
        test_records.extend(group[n_train + n_val:])

    # Write manifests
    def save_records(records_list, filepath):
        payload = []
        for r in records_list:
            payload.append({
                "path": os.path.relpath(r.path, ROOT).replace("\\", "/"),
                "label": r.label,
                "class": r.class_name,
                "source": r.source
            })
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    save_records(train_records, TRAIN_RECORDS_PATH)
    save_records(val_records, VAL_RECORDS_PATH)
    save_records(test_records, TEST_RECORDS_PATH)

    print("Saved JSON split manifests to outputs/")
    return len(train_records), len(val_records), len(test_records)

def main():
    print("=" * 64)
    print("Step 1: Cleaning dataset...")
    print("=" * 64)
    records = collect_original_images()
    original_count = len(records)
    print(f"Found {original_count} original images.")

    duplicate_paths, num_cross_class_pairs = find_cross_class_duplicates(records)
    removed_count = len(duplicate_paths)
    print(f"Found {removed_count} unique images in {num_cross_class_pairs} cross-class near-duplicate pairs.")

    kept_records = build_cleaned_dataset(records, duplicate_paths)
    save_csv_manifest(kept_records)

    # Summary for the Step 7 report
    from collections import Counter
    class_counts = Counter(r.class_name for r in kept_records)
    source_counts = Counter(r.source for r in kept_records)
    print(f"\nCleaned dataset summary:")
    print(f"  Original images:  {original_count}")
    print(f"  Removed (dupes):  {removed_count}")
    print(f"  Kept images:      {len(kept_records)}")
    print(f"  Healthy:          {class_counts['healthy']}")
    print(f"  Parkinson:        {class_counts['parkinson']}")
    print(f"\nSource breakdown:")
    for src, cnt in sorted(source_counts.items()):
        print(f"  {src:<30}: {cnt}")

    print("\n" + "=" * 64)
    print("Step 2: Performing source-aware stratified split...")
    print("=" * 64)
    n_train, n_val, n_test = create_splits(kept_records)
    print(f"Splits generated:")
    print(f"  Train:      {n_train}")
    print(f"  Validation: {n_val}")
    print(f"  Test:       {n_test}")
    print(f"  Total:      {n_train + n_val + n_test}")
    print("\nDone. JSON manifests saved to outputs/")

if __name__ == "__main__":
    main()
