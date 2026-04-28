#!/usr/bin/env python3
"""
Filter merged head detection dataset.

Removes images with too few (< MIN_HEADS) or too many (> MAX_HEADS) heads.
Creates a clean dataset ready for training with optional caching.
"""

import json
import os
import pickle
import shutil
import argparse
from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.progress import track


console = Console()


def load_or_build_annotation_cache(input_json: str, cache_file: str) -> dict:
    """
    Load cached annotations or build and save new cache.

    Args:
        input_json: Path to input COCO annotations JSON
        cache_file: Path to cache file

    Returns:
        Dictionary mapping image IDs to lists of annotations.
    """
    cache_path = Path(cache_file)

    if cache_path.exists():
        console.print("[blue]Loading cached annotations grouping...[/blue]")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    console.print("[blue]Building annotations cache (runs once)...[/blue]")
    with open(input_json) as f:
        data = json.load(f)

    ann_by_image = defaultdict(list)
    for ann in track(data["annotations"], description="Grouping annotations"):
        if ann.get("category_id") == 1:
            ann_by_image[ann["image_id"]].append(ann)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(ann_by_image, f)

    console.print(f"[green]Cache saved to[/green] {cache_path}")
    return ann_by_image


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter head detection dataset by number of heads per image"
    )
    parser.add_argument(
        "--input-json",
        type=str,
        default="merged_dataset/annotations.json",
        help="Path to input COCO annotations JSON",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="merged_dataset/images",
        help="Directory containing source images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="filtered_dataset",
        help="Output directory for filtered dataset",
    )
    parser.add_argument(
        "--min-heads",
        type=int,
        default=1,
        help="Minimum number of heads per image to keep",
    )
    parser.add_argument(
        "--max-heads",
        type=int,
        default=60,
        help="Maximum number of heads per image to keep",
    )
    parser.add_argument(
        "--cache-file",
        type=str,
        default="cache/ann_by_image.pkl",
        help="Path to annotation cache file",
    )

    args = parser.parse_args()

    # Load or build annotation cache
    ann_by_image = load_or_build_annotation_cache(args.input_json, args.cache_file)

    # Load image metadata
    console.print("[blue]Loading image metadata...[/blue]")
    with open(args.input_json) as f:
        data = json.load(f)

    kept_images = []
    kept_annotations = []
    new_img_id = 0
    new_ann_id = 0

    removed_empty = 0
    removed_too_many = 0

    Path(args.output_dir, "images").mkdir(parents=True, exist_ok=True)

    for img in track(data["images"], description="Filtering & copying images"):
        img_id = img["id"]
        anns = ann_by_image.get(img_id, [])
        head_count = len(anns)

        if head_count < args.min_heads:
            removed_empty += 1
            continue
        if head_count > args.max_heads:
            removed_too_many += 1
            continue

        # Copy image
        src = Path(args.image_dir) / img["file_name"]
        dst = Path(args.output_dir) / "images" / img["file_name"]
        if src.exists():
            shutil.copy(src, dst)
        else:
            console.print(f"[yellow]Missing image:[/yellow] {img['file_name']}")

        kept_images.append({**img, "id": new_img_id})

        # Copy annotations with new ids
        for ann in anns:
            kept_annotations.append({
                **ann,
                "id": new_ann_id,
                "image_id": new_img_id,
            })
            new_ann_id += 1

        new_img_id += 1

    # Save filtered dataset
    filtered_data = {
        "images": kept_images,
        "annotations": kept_annotations,
        "categories": data["categories"],
    }

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_dir) / "annotations.json", "w", encoding="utf-8") as f:
        json.dump(filtered_data, f, indent=2)

    # Summary output
    total_removed = removed_empty + removed_too_many

    console.print("\n[bold green]Filtering complete![/bold green]")
    console.print(f"Kept:          [green]{len(kept_images)}[/green] images")
    console.print(f"Removed empty: [yellow]{removed_empty}[/yellow] images (< {args.min_heads} heads)")
    console.print(f"Removed many:  [red]{removed_too_many}[/red] images (> {args.max_heads} heads)")
    console.print(f"Total removed: [bold]{total_removed}[/bold] images")
    console.print(f"New dataset ready at: [cyan]{args.output_dir}/[/cyan]")


if __name__ == "__main__":
    main()