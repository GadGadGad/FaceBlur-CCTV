#!/usr/bin/env python3
"""
Splits a COCO-format dataset into train/test/validation sets
COPIES images into corresponding split folders and generates separate JSON annotation for each split.
"""
import os
import json
import random
import shutil
from collections import defaultdict
from rich import print
from rich.progress import track

random.seed(42)

INPUT_JSON = "filtered_dataset/annotations.json"
IMAGE_DIR = "filtered_dataset/images"
OUTPUT_DIR = "rf_dataset"

TEST_RATIO = 0.05
VAL_RATIO = 0.05
TRAIN_RATIO = 1.0 - TEST_RATIO - VAL_RATIO

for split in ["train", "valid", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

with open(INPUT_JSON) as f:
    data = json.load(f)

images = data["images"]
annotations = data["annotations"]

ann_by_image = defaultdict(list)
for ann in annotations:
    ann_by_image[ann["image_id"]].append(ann)

random.shuffle(images)

train_idx = int(len(images) * TRAIN_RATIO)
val_idx = train_idx + int(len(images) * VAL_RATIO)

train_imgs = images[:train_idx]
val_imgs = images[train_idx:val_idx]
test_imgs = images[val_idx:]

print(f"[green]Train:[/green] {len(train_imgs)} | [yellow]Val:[/yellow] {len(val_imgs)} | [blue]Test:[/blue] {len(test_imgs)}")


def build_split(img_list, split_name):
    """
    Processes a list of images for a specific split, copeies the files,
    and re-indexes annotations to mate the new image IDs.

    Args:
        img_list: List of image dictionaries from the source COCO JSON.
        split_name: Name of the split (e.g. "train", "val", "test").

    Returns:
        dict with "images", "annotations", "categories" keys for a split
    """
    new_images = []
    new_annotations = []
    ann_id = 0
    new_img_id = 0

    for img in track(img_list, description=f"Processing {split_name}"):
        src = os.path.join(IMAGE_DIR, img["file_name"])
        dst = os.path.join(OUTPUT_DIR, split_name, img["file_name"])

        if not os.path.exists(src):
            continue

        shutil.copy(src, dst)

        new_images.append({**img, "id": new_img_id})

        for ann in ann_by_image.get(img["id"], []):
            new_annotations.append({
                **ann,
                "id": ann_id,
                "image_id": new_img_id
            })
            ann_id += 1

        new_img_id += 1

    return {
        "images": new_images,
        "annotations": new_annotations,
        "categories": data["categories"]
    }


splits = {
    "train": train_imgs,
    "valid": val_imgs,
    "test": test_imgs
}

for split_name, split_imgs in splits.items():
    if not split_imgs:
        continue
    split_data = build_split(split_imgs, split_name)
    output_path = os.path.join(OUTPUT_DIR, split_name, "_annotations.coco.json")
    with open(output_path, "w") as f:
        json.dump(split_data, f, indent=2)

print("[bold green]Dataset split complete[/bold green]")