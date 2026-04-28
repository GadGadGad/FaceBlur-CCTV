#!/usr/bin/env python3
"""
RF-DETR Evaluation Script with COCO mAP.

Runs inference using RFDETRSmall and evaluates results against COCO-format annotations.
Supports both 1-class (head) and 2-class (person+head) models.
"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Add RF-DETR to Python path
sys.path.insert(0, os.path.join(os.getcwd(), "rf-detr"))
from rfdetr import RFDETRSmall

from rich.console import Console
from rich.progress import track
from rich.table import Table


def evaluate(
    model_path: str,
    ann_file: str,
    img_dir: str,
    num_classes: int = 1,
    size: int = 640,
    device: str = "cuda",
    conf: float = 0.001,
) -> None:
    """
    Evaluate RF-DETR model on COCO-style dataset.

    Args:
        model_path: Path to pretrained .pth weights.
        ann_file: Path to COCO annotations JSON.
        img_dir: Directory containing validation images.
        num_classes: Number of classes the model was trained with (1 or 2).
        size: Input image size for inference.
        device: Device to run inference on.
        conf: Confidence threshold for detections.
    """
    console = Console()

    console.print(f"[blue]Loading model:[/blue] {model_path}")
    model = RFDETRSmall(
        pretrain_weights=model_path,
        num_classes=num_classes,
        device=device,
    )
    model.optimize_for_inference()

    coco_gt = COCO(ann_file)
    img_ids = coco_gt.getImgIds()

    results = []
    console.print(f"Running inference on {len(img_ids)} images...")

    for img_id in track(img_ids, description="Evaluating"):
        img_info = coco_gt.loadImgs(img_id)[0]
        img_path = os.path.join(img_dir, img_info["file_name"])

        if not os.path.exists(img_path):
            continue

        # Predict directly from path (handles RGB conversion correctly)
        detections = model.predict(img_path, threshold=conf, size=size)

        if detections is None:
            continue

        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i]
            score = detections.confidence[i]
            cls_id = detections.class_id[i]

            # Map model classes to COCO category ids
            if num_classes == 2:
                if cls_id == 1:        # head
                    coco_cls_id = 1
                elif cls_id == 0:      # person (usually ignored)
                    coco_cls_id = 0
                else:
                    continue
            else:
                coco_cls_id = 1  # single-class head

            results.append({
                "image_id": img_id,
                "category_id": coco_cls_id,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })

    if not results:
        console.print("[red]No detections found![/red]")
        return

    # Save temporary results and run COCO evaluation
    res_file = "rfdetr_eval_results.json"
    with open(res_file, "w") as f:
        json.dump(results, f)

    coco_dt = coco_gt.loadRes(res_file)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    _print_metrics_table(coco_eval)

    # Cleanup
    if os.path.exists(res_file):
        os.remove(res_file)


def _print_metrics_table(coco_eval: COCOeval) -> None:
    """
    Print evaluation metrics in a table format.
    
    Args:
        coco_eval: COCOeval object.
    """
    console = Console()
    s = coco_eval.stats

    table = Table(title="Validation Metrics", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    p, r = s[0], s[8]
    f1 = (2 * p * r) / (p + r + 1e-8) if (p + r) > 0 else 0.0

    metrics = [
        ("mAP", s[0]),
        ("mAP@50", s[1]),
        ("mAP@75", s[2]),
        ("F1 Score", f1),
        ("AP (small)", s[3]),
        ("AP (med)", s[4]),
        ("AP (large)", s[5]),
        ("AR@1", s[6]),
        ("AR@10", s[7]),
        ("AR@100", s[8]),
        ("AR (small)", s[9]),
        ("AR (med)", s[10]),
        ("AR (large)", s[11]),
    ]

    for name, val in metrics:
        color = "green" if val > 0.5 else ("yellow" if val > 0.2 else "red")
        table.add_row(name, f"[{color}]{val:.4f}[/]")

    console.print("\n")
    console.print(table)
    console.print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RF-DETR model")
    parser.add_argument("--weights", type=str, required=True, help="Path to model weights")
    parser.add_argument("--ann", type=str, default="data/CrowdHuman/val_head_only.json",
                        help="Path to COCO annotations")
    parser.add_argument("--img", type=str, default="data/CrowdHuman/Images",
                        help="Directory containing images")
    parser.add_argument("--classes", type=int, default=1, help="Number of classes (1 or 2)")
    parser.add_argument("--size", type=int, default=512, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold")

    args = parser.parse_args()

    evaluate(
        model_path=args.weights,
        ann_file=args.ann,
        img_dir=args.img,
        num_classes=args.classes,
        size=args.size,
        conf=args.conf,
    )