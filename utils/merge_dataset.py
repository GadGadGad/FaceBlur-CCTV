#!/usr/bin/env python3
"""
Merge multiple head detection datasets into a unified COCO format.

Combines images and annotations from several source datasets,
normalizing category IDs to a single "head" class.
"""

import argparse
import json
import os
import shutil
from collections.abc import Iterable
from pathlib import Path

from rich.console import Console
from rich.progress import track


DATASETS = [
    "DATA_S_HEAD",
    "HEAD_DETECTION_CCTV",
    "HEAD_DETECTION_CCTV_B",
    "HUMAN_HEAD_DETECTION",
    "SCUT-HEAD_A",
    "TEAM_CAPY",
    "SCUT-HEAD_B",
    "HEAD_BUS",
]


def is_head(name: str) -> bool:
    """Check if category name represents a head."""
    return name.lower() in {"head", "heads"}


def merge_datasets(
    base_dir: str | Path = "data",
    output_dir: str | Path = "merged_dataset",
) -> None:
    """
    Merge multiple COCO datasets into a single head-only dataset.

    Args:
        base_dir: Path to the base directory containing source datasets.
        output_dir: Path where the merged dataset will be saved.
    """
    base_dir = Path(base_dir)
    output_dir = Path(output_dir)
    output_images_dir = output_dir / "images"
    output_images_dir.mkdir(parents=True, exist_ok=True)

    merged = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "head"}],
    }

    img_id = 0
    ann_id = 0
    console = Console()

    for dataset in DATASETS:
        for split in ("train", "valid", "test"):
            ann_path = base_dir / dataset / split / "_annotations.coco.json"
            if not ann_path.exists():
                continue

            with open(ann_path) as f:
                data = json.load(f)

            # Determine valid head category IDs
            valid_cat_ids = {
                cat["id"] for cat in data["categories"] if is_head(cat["name"])
            }

            img_map = {}

            for img in track(
                data["images"],
                description=f"{dataset}/{split} images",
            ):
                new_name = f"{dataset}_{img['file_name']}"
                src = base_dir / dataset / split / img["file_name"]
                dst = output_images_dir / new_name

                if src.exists():
                    shutil.copy(src, dst)

                merged["images"].append({
                    "id": img_id,
                    "file_name": new_name,
                    "width": img["width"],
                    "height": img["height"],
                })

                img_map[img["id"]] = img_id
                img_id += 1

            # Process annotations
            for ann in data["annotations"]:
                if ann["category_id"] not in valid_cat_ids:
                    continue

                merged["annotations"].append({
                    "id": ann_id,
                    "image_id": img_map[ann["image_id"]],
                    "category_id": 1,
                    "bbox": ann["bbox"],
                    "area": ann["area"],
                    "iscrowd": ann.get("iscrowd", 0),
                })
                ann_id += 1

    # Save merged dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "annotations.json", "w") as f:
        json.dump(merged, f, indent=2)

    console.print(
        f"[green]Done.[/] Merged {len(merged['images'])} images "
        f"and {len(merged['annotations'])} annotations."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge multiple head detection datasets into unified COCO format."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default="data",
        help="Base directory containing source datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="merged_dataset",
        help="Output directory for merged dataset",
    )
    args = parser.parse_args()

    merge_datasets(base_dir=args.base_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()