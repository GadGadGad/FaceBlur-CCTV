#!/usr/bin/env python3
"""
Converts CrowdHuman dataset (.odgt format) to COCO JSON format.

Supports two modes:
  - head   : Only head annotations (hbox) → category 1
  - 2class : Person (vbox) + Head (hbox) → categories 1 and 2
"""

import argparse
import json
from pathlib import Path

from PIL import Image
from rich.console import Console


def load_odgt(odgt_path: str | Path) -> list[dict]:
    """Load CrowdHuman ODGT file into list of dictionaries.

    Args:
        odgt_path: Path to .odgt annotation file.

    Returns:
        List of parsed annotation entries.
    """
    with open(odgt_path, encoding="utf-8") as f:
        return [json.loads(line.strip()) for line in f if line.strip()]


def convert_crowdhuman_to_coco(
    odgt_path: str | Path,
    img_dir: str | Path,
    output_json: str | Path,
    mode: str = "head",
) -> None:
    """Convert CrowdHuman ODGT to COCO JSON.

    Args:
        odgt_path: Path to .odgt annotation file.
        img_dir: Directory containing images.
        output_json: Output COCO JSON path.
        mode: "head" (default) or "2class".
    """
    console = Console()
    console.print(f"[blue]Processing[/blue] {odgt_path} [cyan](mode={mode})[/cyan]")

    # Categories
    if mode == "2class":
        categories = [
            {"id": 1, "name": "person"},
            {"id": 2, "name": "head"},
        ]
    else:
        categories = [{"id": 1, "name": "head"}]

    coco = {
        "images": [],
        "annotations": [],
        "categories": categories,
    }

    ann_id = 1
    img_dir = Path(img_dir)

    for i, data in enumerate(load_odgt(odgt_path)):
        img_id = data["ID"]
        filename = f"{img_id}.jpg"
        img_path = img_dir / filename

        if not img_path.exists():
            continue

        with Image.open(img_path) as img:
            width, height = img.size

        coco["images"].append({
            "id": i,
            "file_name": filename,
            "width": width,
            "height": height,
        })

        for obj in data.get("gtboxes", []):
            is_ignore = (
                obj.get("extra", {}).get("ignore", 0) == 1
                or obj.get("tag") == "mask"
            )

            # Head annotation
            if "hbox" in obj:
                bbox = obj["hbox"]
                if bbox[2] > 0 and bbox[3] > 0:
                    cat_id = 2 if mode == "2class" else 1
                    coco["annotations"].append({
                        "id": ann_id,
                        "image_id": i,
                        "category_id": cat_id,
                        "bbox": bbox,
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 1 if is_ignore else 0,
                    })
                    ann_id += 1

            # Person annotation (2class mode only)
            if mode == "2class" and "vbox" in obj:
                bbox = obj["vbox"]
                if bbox[2] > 0 and bbox[3] > 0:
                    coco["annotations"].append({
                        "id": ann_id,
                        "image_id": i,
                        "category_id": 1,  # person
                        "bbox": bbox,
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 1 if is_ignore else 0,
                    })
                    ann_id += 1

    # Save
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    console.print(
        f"[green]Saved[/green] {len(coco['images'])} images + "
        f"{len(coco['annotations'])} annotations → [bold]{output_json}[/bold]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert CrowdHuman ODGT to COCO JSON"
    )
    parser.add_argument(
        "--odgt",
        type=Path,
        default="data/CrowdHuman/annotation_val.odgt",
        help="Path to input .odgt file",
    )
    parser.add_argument(
        "--img-dir",
        type=Path,
        default="data/CrowdHuman/Images",
        help="Directory containing images",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default="data/CrowdHuman/val_head_only.json",
        help="Path to output COCO JSON",
    )
    parser.add_argument(
        "--mode",
        choices=["head", "2class"],
        default="head",
        help="Conversion mode: 'head' (default) or '2class'",
    )
    args = parser.parse_args()

    convert_crowdhuman_to_coco(
        odgt_path=args.odgt,
        img_dir=args.img_dir,
        output_json=args.out,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()