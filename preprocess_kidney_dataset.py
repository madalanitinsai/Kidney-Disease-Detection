"""Select 1,000 images per class and create exact-duplicate-safe data splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


CLASSES = ("Cyst", "Normal", "Stone", "Tumor")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TARGET_PER_CLASS = 1_000
RANDOM_SEED = 42
SPLIT_NAMES = ("train", "validation", "test")


def find_source_root(start: Path) -> Path:
    for candidate in (start.resolve(), *start.resolve().parents):
        if all((candidate / class_name).is_dir() for class_name in CLASSES):
            return candidate
    raise FileNotFoundError(
        "Could not locate the original dataset's Cyst, Normal, Stone, and Tumor "
        "folders at this script's location or in its parent folders."
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_source(source_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    original_counts: dict[str, int] = {}
    unreadable: list[str] = []

    for class_name in CLASSES:
        class_root = source_root / class_name
        image_paths = sorted(
            path
            for path in class_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        original_counts[class_name] = len(image_paths)
        for path in image_paths:
            try:
                digest = sha256_file(path)
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError) as error:
                unreadable.append(f"{path}: {error}")
                continue
            records.append(
                {
                    "path": path.resolve(),
                    "class_name": class_name,
                    "sha256": digest,
                    "relative_path": path.relative_to(class_root),
                }
            )

    if unreadable:
        examples = "\n".join(unreadable[:10])
        raise ValueError(
            f"Found {len(unreadable)} unreadable image(s); no dataset was created.\n"
            f"Examples:\n{examples}"
        )

    if any(original_counts[class_name] == 0 for class_name in CLASSES):
        raise ValueError("Every required class folder must contain at least one image.")
    if len(records) != sum(original_counts.values()):
        raise AssertionError("The scan did not account for every source image.")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["sha256"]].append(record)
    cross_class_groups = [
        digest
        for digest, members in groups.items()
        if len({member["class_name"] for member in members}) > 1
    ]
    if cross_class_groups:
        raise ValueError(
            "Exact duplicate image content was found with conflicting class labels; "
            f"example SHA256: {cross_class_groups[0]}"
        )

    duplicate_groups_by_class = {
        class_name: sum(
            len(members) > 1
            for members in groups.values()
            if members[0]["class_name"] == class_name
        )
        for class_name in CLASSES
    }
    summary = {
        "original_counts": original_counts,
        "total_original_images": len(records),
        "exact_duplicate_groups": sum(len(members) > 1 for members in groups.values()),
        "exact_duplicate_extra_files": sum(len(members) - 1 for members in groups.values()),
        "exact_duplicate_groups_by_class": duplicate_groups_by_class,
        "unique_sha256_groups": len(groups),
        "patient_identifiers_available": False,
    }
    return records, summary


def select_exact_count(
    class_records: list[dict[str, Any]],
    class_name: str,
    target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Choose whole SHA256 groups with a seeded subset-sum selection."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in class_records:
        groups[record["sha256"]].append(record)

    candidates = list(groups.items())
    rng.shuffle(candidates)
    previous: dict[int, tuple[int, str] | None] = {0: None}
    for digest, members in candidates:
        size = len(members)
        if size > target:
            continue
        for current_total in range(target, size - 1, -1):
            prior_total = current_total - size
            if current_total not in previous and prior_total in previous:
                previous[current_total] = (prior_total, digest)
        if target in previous:
            break

    if target not in previous:
        achievable = sorted(previous)
        lower = max((value for value in achievable if value < target), default=0)
        raise ValueError(
            f"Cannot select exactly {target} {class_name} images while keeping "
            "SHA256 duplicate groups intact. "
            f"The closest reachable count below the target is {lower}. "
            "No target was changed and no output dataset was created."
        )

    chosen_hashes: set[str] = set()
    current_total = target
    while current_total:
        step = previous[current_total]
        if step is None:
            raise AssertionError("Subset-sum reconstruction failed.")
        prior_total, digest = step
        chosen_hashes.add(digest)
        current_total = prior_total

    selected = [
        record
        for digest, members in candidates
        if digest in chosen_hashes
        for record in members
    ]
    if len(selected) != target:
        raise AssertionError(
            f"Selected {len(selected)} {class_name} images instead of {target}."
        )
    return selected


def make_grouped_splits(
    selected_records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Split selected records into approximately 70/15/15 stratified partitions."""
    frame = pd.DataFrame(selected_records)
    labels = frame["class_name"].to_numpy()
    groups = frame["sha256"].to_numpy()
    indices = range(len(frame))

    outer = StratifiedGroupKFold(
        n_splits=10, shuffle=True, random_state=RANDOM_SEED
    )
    folds = [
        heldout_indices
        for _, heldout_indices in outer.split(indices, labels, groups)
    ]
    if len(folds) != 10:
        raise RuntimeError("Unable to create the outer grouped split.")
    temporary_indices = np.concatenate(folds[:3])
    train_indices = np.concatenate(folds[3:])
    inner = StratifiedGroupKFold(
        n_splits=2, shuffle=True, random_state=RANDOM_SEED + 1
    )
    validation_relative, test_relative = next(
        inner.split(
            temporary_indices,
            labels[temporary_indices],
            groups[temporary_indices],
        )
    )
    partitions = {
        "train": frame.iloc[train_indices],
        "validation": frame.iloc[temporary_indices[validation_relative]],
        "test": frame.iloc[temporary_indices[test_relative]],
    }
    splits = {
        name: partition.to_dict(orient="records")
        for name, partition in partitions.items()
    }
    for split_name, split_records in splits.items():
        if not split_records or {
            record["class_name"] for record in split_records
        } != set(CLASSES):
            raise ValueError(
                f"The {split_name} split is empty or missing a required class."
            )

    hash_sets = {
        name: {record["sha256"] for record in split_records}
        for name, split_records in splits.items()
    }
    for index, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[index + 1 :]:
            overlap = hash_sets[first] & hash_sets[second]
            if overlap:
                raise AssertionError(
                    f"{len(overlap)} duplicate hash group(s) overlap "
                    f"{first} and {second}."
                )
    return splits


def counts_by_class(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(record["class_name"] for record in records)
    return {class_name: counts.get(class_name, 0) for class_name in CLASSES}


def build_report(
    source_summary: dict[str, Any],
    selected_records: list[dict[str, Any]],
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    hash_sets = {
        name: {record["sha256"] for record in split_records}
        for name, split_records in splits.items()
    }
    overlaps = {
        f"{first}_vs_{second}": len(hash_sets[first] & hash_sets[second])
        for index, first in enumerate(SPLIT_NAMES)
        for second in SPLIT_NAMES[index + 1 :]
    }
    return {
        **source_summary,
        "target_per_class": TARGET_PER_CLASS,
        "selected_counts": counts_by_class(selected_records),
        "selected_total": len(selected_records),
        "random_seed": RANDOM_SEED,
        "split_counts": {
            split_name: {
                "total": len(split_records),
                "by_class": counts_by_class(split_records),
                "percentage": round(100 * len(split_records) / len(selected_records), 2),
            }
            for split_name, split_records in splits.items()
        },
        "duplicate_leakage_verification": {
            "passed": all(overlap_count == 0 for overlap_count in overlaps.values()),
            "sha256_group_overlaps": overlaps,
        },
        "patient_level_leakage_prevention": False,
        "limitations": [
            "The supplied CSV contains no patient identifiers; patient-level splitting was not possible.",
            "SHA256 detects exact byte-identical files only, not re-encoded images or different CT slices from one patient.",
        ],
    }


def write_dataset(
    output_root: Path,
    selected_records: list[dict[str, Any]],
    splits: dict[str, list[dict[str, Any]]],
    report: dict[str, Any],
) -> None:
    if output_root.exists():
        raise FileExistsError(
            f"Output path already exists: {output_root}. Nothing was overwritten. "
            "Choose a new --output-dir."
        )
    output_root.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=f".{output_root.name}.tmp-", dir=output_root.parent
    ) as temporary_name:
        staging_root = Path(temporary_name)
        manifest_rows: list[dict[str, Any]] = []
        for split_name in SPLIT_NAMES:
            for record in splits[split_name]:
                class_name = record["class_name"]
                relative_path = Path(record["relative_path"])
                staged_path = staging_root / split_name / class_name / relative_path
                staged_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(record["path"], staged_path)
                if sha256_file(staged_path) != record["sha256"]:
                    raise IOError(f"SHA256 mismatch after copying {record['path']}")
                manifest_rows.append(
                    {
                        "split": split_name,
                        "class_name": class_name,
                        "sha256": record["sha256"],
                        "source_path": str(record["path"]),
                        "dataset_path": (
                            Path(split_name) / class_name / relative_path
                        ).as_posix(),
                    }
                )

        if len(manifest_rows) != len(selected_records):
            raise AssertionError("The copied manifest does not match the selection.")
        pd.DataFrame(manifest_rows).to_csv(
            staging_root / "selected_manifest.csv", index=False
        )
        with (staging_root / "preprocessing_report.json").open(
            "w", encoding="utf-8"
        ) as report_file:
            json.dump(report, report_file, indent=2)

        report_lines = [
            "Kidney dataset preprocessing report",
            f"Random seed: {report['random_seed']}",
            f"Original images: {report['total_original_images']}",
            "Original class counts:",
        ]
        report_lines.extend(
            f"  {name}: {count}"
            for name, count in report["original_counts"].items()
        )
        report_lines.extend(
            [
                f"Exact duplicate groups: {report['exact_duplicate_groups']}",
                f"Extra duplicate files: {report['exact_duplicate_extra_files']}",
                "Selected class counts:",
            ]
        )
        report_lines.extend(
            f"  {name}: {count}" for name, count in report["selected_counts"].items()
        )
        report_lines.append("Split counts:")
        for split_name, split_summary in report["split_counts"].items():
            report_lines.append(
                f"  {split_name}: {split_summary['total']} "
                f"({split_summary['percentage']}%) "
                f"{split_summary['by_class']}"
            )
        report_lines.append(
            "Duplicate leakage verification: "
            f"{'PASS' if report['duplicate_leakage_verification']['passed'] else 'FAIL'} "
            f"{report['duplicate_leakage_verification']['sha256_group_overlaps']}"
        )
        report_lines.extend(
            [
                "Patient-level leakage prevention: NOT PERFORMED (no patient IDs supplied).",
                "SHA256 only detects exact byte-identical files.",
            ]
        )
        (staging_root / "preprocessing_report.txt").write_text(
            "\n".join(report_lines) + "\n", encoding="utf-8"
        )
        staging_root.rename(output_root)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Select exactly 1,000 kidney images per class, grouping exact "
            "SHA256 duplicates and creating leakage-safe data splits."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Original dataset root (defaults to the project folder containing this script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New output folder (defaults to <source-dir>/kidney_dataset_4000).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    source_root = (
        args.source_dir.resolve()
        if args.source_dir
        else find_source_root(project_root)
    )
    output_root = (
        args.output_dir.resolve()
        if args.output_dir
        else source_root / "kidney_dataset_4000"
    )
    if output_root == source_root:
        raise ValueError("The output directory must differ from the source directory.")
    if any(
        output_root == source_root / class_name
        or source_root / class_name in output_root.parents
        for class_name in CLASSES
    ):
        raise ValueError("The output directory cannot be inside an original class folder.")

    if output_root.exists():
        raise FileExistsError(
            f"Output path already exists: {output_root}. Nothing was overwritten. "
            "Choose a new --output-dir."
        )

    records, source_summary = scan_source(source_root)
    selected_records: list[dict[str, Any]] = []
    for class_index, class_name in enumerate(CLASSES):
        class_records = [
            record for record in records if record["class_name"] == class_name
        ]
        selected_records.extend(
            select_exact_count(
                class_records,
                class_name,
                TARGET_PER_CLASS,
                random.Random(RANDOM_SEED + class_index),
            )
        )

    if counts_by_class(selected_records) != {
        class_name: TARGET_PER_CLASS for class_name in CLASSES
    }:
        raise AssertionError("The selected dataset does not have exactly 1,000 per class.")

    splits = make_grouped_splits(selected_records)
    report = build_report(source_summary, selected_records, splits)
    write_dataset(output_root, selected_records, splits, report)

    print(f"Created separate dataset: {output_root}")
    print(f"Original counts: {report['original_counts']}")
    print(f"Exact duplicate groups: {report['exact_duplicate_groups']}")
    print(f"Extra duplicate files: {report['exact_duplicate_extra_files']}")
    print(f"Selected counts: {report['selected_counts']}")
    print(
        "Split counts: "
        + str(
            {
                name: value["total"]
                for name, value in report["split_counts"].items()
            }
        )
    )
    print(
        "Duplicate leakage verification: "
        f"{'PASS' if report['duplicate_leakage_verification']['passed'] else 'FAIL'} "
        f"{report['duplicate_leakage_verification']['sha256_group_overlaps']}"
    )
    print(
        "Patient-level leakage prevention: not performed; the CSV has no patient IDs."
    )


if __name__ == "__main__":
    main()
