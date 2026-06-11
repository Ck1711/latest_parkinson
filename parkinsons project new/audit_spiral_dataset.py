"""
Audit the Parkinson spiral image dataset: sources, exact duplicates, near-duplicates.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from PIL import Image
import imagehash

ROOT = os.path.abspath(os.path.dirname(__file__))
DATASET_ROOT = os.path.join(ROOT, "dataset", "spiral", "all")
OUTPUT_PATH = os.path.join(ROOT, "outputs", "dataset_audit.csv")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NEAR_DUP_HAMMING = 5


@dataclass
class ImageInfo:
    path: str
    filename: str
    class_name: str
    label: str
    source: str
    patient_id: str  # New field for patient grouping
    sha256: str = ""
    phash: str = ""


@dataclass
class SourceStats:
    source: str
    healthy: int = 0
    parkinson: int = 0
    exact_duplicate_files: int = 0
    exact_duplicate_groups: int = 0
    cross_class_exact_duplicates: int = 0
    near_duplicate_pairs: int = 0
    near_duplicate_cross_class_pairs: int = 0
    shared_filename_conflicts: int = 0
    class_exclusive: str = ""
    notes: str = ""

    @property
    def total(self) -> int:
        return self.healthy + self.parkinson


def classify_source(filename: str) -> str:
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

# Extract patient ID from filename (numeric part after any prefix)
def extract_patient_id(filename: str) -> str:
    match = re.search(r"\d+", filename)
    return match.group(0) if match else "unknown"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path: str) -> imagehash.ImageHash:
    with Image.open(path) as image:
        return imagehash.phash(image)


def collect_images() -> list[ImageInfo]:
    records: list[ImageInfo] = []
    for class_name in ("healthy", "parkinson"):
        class_dir = os.path.join(DATASET_ROOT, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Missing directory: {class_dir}")

        for filename in sorted(os.listdir(class_dir)):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            records.append(
                ImageInfo(
                    path=os.path.join(class_dir, filename),
                    filename=filename,
                    class_name=class_name,
                    label=class_name,
                    source=classify_source(filename),
                    patient_id=extract_patient_id(filename),
                )
            )
    return records


def compute_hashes(records: list[ImageInfo]) -> None:
    total = len(records)
    for index, record in enumerate(records, start=1):
        record.sha256 = sha256_file(record.path)
        record.phash = str(perceptual_hash(record.path))
        if index % 500 == 0 or index == total:
            print(f"  Hashed {index}/{total} images...")


def analyze_source(
    source: str,
    items: list[ImageInfo],
    near_dup_pairs: list[tuple[ImageInfo, ImageInfo, int]],
) -> SourceStats:
    stats = SourceStats(source=source)
    stats.healthy = sum(1 for item in items if item.class_name == "healthy")
    stats.parkinson = sum(1 for item in items if item.class_name == "parkinson")

    if stats.healthy == 0:
        stats.class_exclusive = "parkinson_only"
    elif stats.parkinson == 0:
        stats.class_exclusive = "healthy_only"
    else:
        stats.class_exclusive = "mixed"

    sha_groups: dict[str, list[ImageInfo]] = defaultdict(list)
    for item in items:
        sha_groups[item.sha256].append(item)

    duplicate_files = 0
    duplicate_groups = 0
    cross_class = 0
    for group in sha_groups.values():
        if len(group) < 2:
            continue
        duplicate_groups += 1
        duplicate_files += len(group) - 1
        classes = {item.class_name for item in group}
        if len(classes) > 1:
            cross_class += len(group)

    stats.exact_duplicate_files = duplicate_files
    stats.exact_duplicate_groups = duplicate_groups
    stats.cross_class_exact_duplicates = cross_class

    source_paths = {item.path for item in items}
    stats.near_duplicate_pairs = sum(
        1
        for left, right, _distance in near_dup_pairs
        if left.path in source_paths and right.path in source_paths
    )
    stats.near_duplicate_cross_class_pairs = sum(
        1
        for left, right, _distance in near_dup_pairs
        if left.path in source_paths
        and right.path in source_paths
        and left.class_name != right.class_name
    )

    filenames_by_class: dict[str, set[str]] = defaultdict(set)
    for item in items:
        filenames_by_class[item.class_name].add(item.filename)
    if len(filenames_by_class) == 2:
        stats.shared_filename_conflicts = len(
            filenames_by_class["healthy"] & filenames_by_class["parkinson"]
        )

    notes: list[str] = []
    if stats.class_exclusive == "healthy_only":
        notes.append("single-class source")
    if stats.class_exclusive == "parkinson_only":
        notes.append("single-class source")
    if duplicate_files:
        notes.append(f"{duplicate_files} exact duplicate files")
    if cross_class:
        notes.append(f"{cross_class} cross-class exact duplicates")
    if stats.near_duplicate_pairs:
        notes.append(f"{stats.near_duplicate_pairs} near-duplicate pairs")
    if stats.near_duplicate_cross_class_pairs:
        notes.append(
            f"{stats.near_duplicate_cross_class_pairs} cross-class near-duplicate pairs"
        )
    if stats.shared_filename_conflicts:
        notes.append(
            f"{stats.shared_filename_conflicts} filenames used in both class folders"
        )
    stats.notes = "; ".join(notes)
    return stats


def find_near_duplicates(records: list[ImageInfo]) -> list[tuple[ImageInfo, ImageInfo, int]]:
    buckets: dict[str, list[ImageInfo]] = defaultdict(list)
    for record in records:
        buckets[record.phash[:4]].append(record)

    pairs: list[tuple[ImageInfo, ImageInfo, int]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for bucket in buckets.values():
        if len(bucket) < 2:
            continue
        for i, left in enumerate(bucket):
            left_hash = imagehash.hex_to_hash(left.phash)
            for right in bucket[i + 1 :]:
                distance = left_hash - imagehash.hex_to_hash(right.phash)
                if distance > NEAR_DUP_HAMMING:
                    continue
                key = tuple(sorted((left.path, right.path)))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                pairs.append((left, right, int(distance)))

    return pairs


def save_report(rows: list[SourceStats]) -> None:
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fieldnames = [
        "source_name",
        "healthy_count",
        "parkinson_count",
        "total_count",
        "exact_duplicate_files",
        "exact_duplicate_groups",
        "cross_class_exact_duplicates",
        "near_duplicate_pairs",
        "near_duplicate_cross_class_pairs",
        "shared_filename_conflicts",
        "class_exclusive",
        "notes",
    ]
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "source_name": row.source,
                    "healthy_count": row.healthy,
                    "parkinson_count": row.parkinson,
                    "total_count": row.total,
                    "exact_duplicate_files": row.exact_duplicate_files,
                    "exact_duplicate_groups": row.exact_duplicate_groups,
                    "cross_class_exact_duplicates": row.cross_class_exact_duplicates,
                    "near_duplicate_pairs": row.near_duplicate_pairs,
                    "near_duplicate_cross_class_pairs": row.near_duplicate_cross_class_pairs,
                    "shared_filename_conflicts": row.shared_filename_conflicts,
                    "class_exclusive": row.class_exclusive,
                    "notes": row.notes,
                }
            )


def print_summary(
    records: list[ImageInfo],
    rows: list[SourceStats],
    near_dup_pairs: list[tuple[ImageInfo, ImageInfo, int]],
) -> None:
    total_healthy = sum(1 for item in records if item.class_name == "healthy")
    total_parkinson = sum(1 for item in records if item.class_name == "parkinson")

    global_sha: dict[str, list[ImageInfo]] = defaultdict(list)
    for item in records:
        global_sha[item.sha256].append(item)

    global_dup_files = sum(len(group) - 1 for group in global_sha.values() if len(group) > 1)
    global_cross_class = sum(
        len(group)
        for group in global_sha.values()
        if len(group) > 1 and len({item.class_name for item in group}) > 1
    )

    print("=" * 72)
    print("SPIRAL DATASET COMPOSITION SUMMARY")
    print(f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 72)
    print(f"Dataset root: {DATASET_ROOT}")
    print(f"Total images: {len(records)}")
    print(f"  Healthy:   {total_healthy}")
    print(f"  Parkinson: {total_parkinson}")
    print()
    print(f"{'Source':<28} {'Healthy':>8} {'Parkinson':>10} {'Total':>8} {'DupFiles':>9} {'NearPairs':>10} {'Class':<16}")
    print("-" * 72)
    for row in sorted(rows, key=lambda item: item.total, reverse=True):
        print(
            f"{row.source:<28} {row.healthy:>8} {row.parkinson:>10} {row.total:>8} "
            f"{row.exact_duplicate_files:>9} {row.near_duplicate_pairs:>10} {row.class_exclusive:<16}"
        )

    print("-" * 72)
    print(f"Global exact duplicate files: {global_dup_files}")
    print(f"Global cross-class exact duplicates: {global_cross_class}")
    print(f"Global near-duplicate pairs (phash distance <= {NEAR_DUP_HAMMING}): {len(near_dup_pairs)}")
    print()
    print("Single-class sources:")
    for row in rows:
        if row.class_exclusive != "mixed":
            print(f"  - {row.source}: {row.class_exclusive} ({row.total} images)")
    print()
    print("Mixed-class sources:")
    for row in rows:
        if row.class_exclusive == "mixed":
            print(f"  - {row.source}: {row.healthy} healthy / {row.parkinson} parkinson")
    print()
    print(f"Report saved: {OUTPUT_PATH}")
    print("=" * 72)


def main() -> None:
    print("Collecting images...")
    records = collect_images()
    print(f"Found {len(records)} images across {len({r.source for r in records})} sources.")
    # Print sample of up to 50 records
    print("\nSample of patient ID extraction (up to 50 files):")
    for r in records[:50]:
        print(f"{r.filename} -> source={r.source}, patient_id={r.patient_id}")

    # Statistics
    total_unique_ids = len({r.patient_id for r in records if r.patient_id != "unknown"})
    missing_ids = sum(1 for r in records if r.patient_id == "unknown")
    from collections import Counter
    patient_counts = Counter(r.patient_id for r in records if r.patient_id != "unknown")
    print("\nPatient ID statistics:")
    print(f"Total unique patient IDs: {total_unique_ids}")
    print(f"Number of files with missing patient IDs: {missing_ids}")
    # Show distribution summary (top 5 most common)
    for pid, cnt in patient_counts.most_common(5):
        print(f"Patient ID {pid}: {cnt} images")
    # Check overlap between classes
    healthy_ids = {r.patient_id for r in records if r.class_name == "healthy" and r.patient_id != "unknown"}
    park_ids = {r.patient_id for r in records if r.class_name == "parkinson" and r.patient_id != "unknown"}
    common_ids = healthy_ids & park_ids
    print(f"Number of patient IDs appearing in both classes: {len(common_ids)}")

    print("Computing SHA256 and perceptual hashes...")
    compute_hashes(records)

    by_source: dict[str, list[ImageInfo]] = defaultdict(list)
    for record in records:
        by_source[record.source].append(record)

    print("Detecting near-duplicates...")
    near_dup_pairs = find_near_duplicates(records)

    rows = [
        analyze_source(source, items, near_dup_pairs)
        for source, items in sorted(by_source.items())
    ]
    save_report(rows)
    print_summary(records, rows, near_dup_pairs)


if __name__ == "__main__":
    main()
