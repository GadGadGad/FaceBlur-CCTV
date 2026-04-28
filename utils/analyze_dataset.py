#!/usr/bin/env python3
"""
Analyzes a COCO dataset to calculate object density and distribution for later filtering.
Generates a CSV Report and prints a summary table.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.progress import track
from rich.table import Table


def analyze_coco_dataset(input_json: str | Path, output_csv: str | Path) -> None:
    """Analyze COCO annotations and generate detailed report.

    Args:
        input_json: Path to COCO annotations JSON file.
        output_csv: Path where CSV report will be saved.
    """
    console = Console()

    with open(input_json) as f:
        data = json.load(f)

    # Count heads per image
    head_count = defaultdict(int)
    for ann in track(data["annotations"], description="Counting heads"):
        if ann.get("category_id") == 1:
            head_count[ann["image_id"]] += 1

    # Build per-image statistics
    rows = []
    for img in track(data["images"], description="Processing images"):
        img_id = img["id"]
        w = img.get("width", 0)
        h = img.get("height", 0)
        area = w * h
        heads = head_count[img_id]
        density = (heads / area * 1_000_000) if area > 0 else 0

        rows.append({
            "file_name": img["file_name"],
            "head_count": heads,
            "width": w,
            "height": h,
            "area_pixels": area,
            "density_heads_per_million_pixels": round(density, 4),
            "image_id": img_id,
        })

    rows.sort(key=lambda x: x["head_count"], reverse=True)

    # Write CSV
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "file_name", "head_count", "width", "height",
            "area_pixels", "density_heads_per_million_pixels", "image_id"
        ])
        writer.writeheader()
        writer.writerows(rows)

    # Summary table
    total_images = len(rows)
    images_with_heads = sum(1 for r in rows if r["head_count"] > 0)
    max_heads = max(r["head_count"] for r in rows)

    table = Table(title="Dataset Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Total images", str(total_images))
    table.add_row("Images with heads", str(images_with_heads))
    table.add_row("Max heads in one image", str(max_heads))

    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze COCO dataset for head detection statistics."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default="filtered_dataset/annotations.json",
        help="Path to input COCO annotations JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default="filtered_dataset_analysis.csv",
        help="Path to output CSV report",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    analyze_coco_dataset(args.input, args.output)


if __name__ == "__main__":
    main()