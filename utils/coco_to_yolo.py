#!/usr/bin/env python3
"""
Convert COCO-format head detection dataset to YOLO format.

Splits the dataset into train/valid/test sets and generates
YOLOv8-compatible label files (.txt) with normalized bounding boxes.
"""

import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.progress import track


random.seed(42)

# Default configuration
DEFAULT_INPUT_JSON = "filtered_dataset/annotations.json"
DEFAULT_IMAGE_DIR = "filtered_dataset/images"
DEFAULT_OUTPUT_DIR = "yolo_dataset"

TEST_RATIO = 0.05
VAL_RATIO = 0.05
TRAIN_RATIO = 1.0 - TEST_RATIO - VAL_RATIO


def coco_bbox_to_yolo(
    bbox: list[float], img_width: int, img_height: int
) -> list[float]:
    """
    Converts [x_min, y_min, w, h] to normalized [x_center, y_center, w, h].
    
    Args:
        bbox (list[float]): Bounding box in [x_min, y_min, w, h] format.
        img_width (int): Width of the image.
        img_height (int): Height of the image.
    
    Returns:
        list[float]: Bounding box in normalized [x_center, y_center, w, h] format.
    """
    x_min, y_min, w, h = bbox
    x_center = (x_min + w / 2) / img_width
    y_center = (y_min + h / 2) / img_height
    w_norm = w / img_width
    h_norm = h / img_height
    return [x_center, y_center, w_norm, h_norm]


def build_split(
    img_list: list[dict],
    split_name: str,
    image_dir: Path,
    output_dir: Path,
    ann_by_image: dict,
) -> None:
    """Process one dataset split: copy images and create YOLO label files."""
    label_count = 0
    skipped = 0
    console = Console()

    for img in track(img_list, description=f"Processing {split_name}"):
        src_img_path = image_dir / img["file_name"]
        if not src_img_path.exists():
            skipped += 1
            continue

        # Copy image
        dst_img_path = output_dir / split_name / "images" / img["file_name"]
        shutil.copy(src_img_path, dst_img_path)

        # Create label
        label_lines = []
        img_id = img["id"]
        img_w = img["width"]
        img_h = img["height"]

        for ann in ann_by_image.get(img_id, []):
            if ann["category_id"] != 1:  # Only head class
                continue
            yolo_box = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
            label_lines.append(
                f"0 {' '.join(f'{x:.6f}' for x in yolo_box)}"
            )
            label_count += 1

        if label_lines:
            label_path = (
                output_dir
                / split_name
                / "labels"
                / f"{Path(img['file_name']).stem}.txt"
            )
            label_path.write_text("\n".join(label_lines))

    console.print(
        f"{split_name}: {len(img_list)} images → {label_count} labels "
        f"(skipped {skipped})"
    )


def create_data_yaml(output_dir: Path) -> None:
    """Generate data.yaml for Ultralytics YOLO training."""
    yaml_content = f"""path: {output_dir.absolute()}
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['head']
"""
    (output_dir / "data.yaml").write_text(yaml_content)


def convert_coco_to_yolo(
    input_json: Path,
    image_dir: Path,
    output_dir: Path,
) -> None:
    """Main conversion pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create directory structure
    for split in ("train", "valid", "test"):
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    # Load COCO data
    with open(input_json) as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]

    # Group annotations by image
    ann_by_image = defaultdict(list)
    for ann in annotations:
        ann_by_image[ann["image_id"]].append(ann)

    # Shuffle and split
    random.shuffle(images)
    train_idx = int(len(images) * TRAIN_RATIO)
    val_idx = train_idx + int(len(images) * VAL_RATIO)

    train_imgs = images[:train_idx]
    val_imgs = images[train_idx:val_idx]
    test_imgs = images[val_idx:]

    console = Console()
    console.print(
        f"Split: Train={len(train_imgs)} | Val={len(val_imgs)} | Test={len(test_imgs)}"
    )

    # Build splits
    splits = {
        "train": train_imgs,
        "valid": val_imgs,
        "test": test_imgs,
    }

    for split_name, img_list in splits.items():
        if img_list:
            build_split(
                img_list=img_list,
                split_name=split_name,
                image_dir=image_dir,
                output_dir=output_dir,
                ann_by_image=ann_by_image,
            )

    create_data_yaml(output_dir)
    console.print(f"[green]YOLO dataset ready at:[/] {output_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert COCO dataset to YOLO format with train/val/test split."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_JSON,
        help="Path to COCO annotations JSON",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help="Directory containing source images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for YOLO dataset",
    )
    args = parser.parse_args()

    convert_coco_to_yolo(
        input_json=args.input,
        image_dir=args.image_dir,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()