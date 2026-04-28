#!/usr/bin/env python3
"""
Debug utility to calculate mAP@50 metrics on different dataset sources.
Helps identify which datasets the model is performing best/worst on.
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import cv2
from rich.console import Console
from rich.table import Table

# Add current directory to path so we can import rtdetrv4_head
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rtdetrv4_head import load_model, preprocess_frame

def evaluate_mAP_by_source():
    """
    Reuns inference on the validatino set and aggregates COOC metrics
    based on the filename prefix.
    """
    # Configuration
    MODEL_CONFIG = "configs/rtv4/rtv4_hgnetv2_s_head.yml"
    MODEL_CHECKPOINT = "outputs/rtv4_hgnetv2_s_head/phase2_full/last.pth"
    VALID_JSON = "rf_dataset/valid/_annotations.coco.json"
    IMAGES_DIR = "rf_dataset/valid"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    CONF_THRES = 0.001  # Low threshold for mAP calculation
    
    console = Console()

    console.print(f"[bold blue]Loading model:[/bold blue] {MODEL_CHECKPOINT}")
    model, postprocessor = load_model(MODEL_CONFIG, MODEL_CHECKPOINT, device=DEVICE)

    console.print(f"[bold blue]Loading validation set:[/bold blue] {VALID_JSON}")
    coco_gt = COCO(VALID_JSON)
    img_ids = coco_gt.getImgIds()
    
    # Get category mapping (important for mAP calculation)
    # The model outputs 0, 1, 2... but COCO might use 1, 2, 3...
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_ids = [c['id'] for c in cats]
    console.print(f"[bold blue]Found Categories in JSON:[/bold blue] {cat_ids}")
    
    # Map model label index to COCO category id
    # Since we have only 1 class, model output 0 usually maps to the first category in JSON
    label_map = {i: cat_id for i, cat_id in enumerate(cat_ids)}
    console.print(f"[bold blue]Mapping model labels:[/bold blue] {label_map}")

    source_to_images = {}
    results_by_source = {}
    
    console.print("\n[bold yellow]Running inference on validation set...[/bold yellow]")
    for img_id in tqdm(img_ids):
        img_info = coco_gt.loadImgs(img_id)[0]
        file_name = img_info['file_name']
        
        # Identify source prefix
        parts = file_name.split('_')
        if len(parts) >= 3:
            source = "_".join(parts[:3])
        else:
            source = parts[0]
            
        if source not in source_to_images:
            source_to_images[source] = []
            results_by_source[source] = []
            
        source_to_images[source].append(img_id)
        
        # Run detection
        img_path = os.path.join(IMAGES_DIR, file_name)
        frame = cv2.imread(img_path)
        if frame is None:
            continue
            
        h, w = frame.shape[:2]
        tensor = preprocess_frame(frame, size=640, device=DEVICE)
        
        with torch.no_grad():
            outputs = model(tensor)
            orig_sizes = torch.tensor([[w, h]], device=DEVICE)
            results = postprocessor(outputs, orig_sizes)
            
        if results:
            res = results[0]
            scores = res["scores"].cpu().numpy()
            boxes = res["boxes"].cpu().numpy()
            labels = res["labels"].cpu().numpy()
            
            for i in range(len(scores)):
                if scores[i] < CONF_THRES:
                    continue
                
                # COCO format: [x, y, w, h]
                x1, y1, x2, y2 = boxes[i]
                
                # Apply the label mapping! (Crucial fix)
                category_id = label_map.get(int(labels[i]), int(labels[i]) + 1)
                
                results_by_source[source].append({
                    "image_id": img_id,
                    "category_id": category_id,
                    "bbox": [float(x1), float(y1), float(max(0, x2 - x1)), float(max(0, y2 - y1))],
                    "score": float(scores[i])
                })

    # Per-source Evaluation
    table = Table(title="mAP@50 by Dataset Source")
    table.add_column("Source", style="cyan")
    table.add_column("Images", justify="right")
    table.add_column("Detections", justify="right")
    table.add_column("mAP@50", style="bold green", justify="right")
    
    all_summaries = []
    
    console.print("\n[bold yellow]Calculating metrics...[/bold yellow]")
    for source in sorted(source_to_images.keys()):
        source_img_ids = source_to_images[source]
        source_results = results_by_source[source]
        
        if not source_results:
            table.add_row(source, str(len(source_img_ids)), "0", "0.000")
            continue

        # Create a temp COCO object for this subset
        subset_json = {
            "images": [coco_gt.loadImgs(i)[0] for i in source_img_ids],
            "annotations": coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=source_img_ids)),
            "categories": coco_gt.loadCats(coco_gt.getCatIds())
        }
        
        temp_gt_path = f"cache/temp_gt_{source}.json"
        os.makedirs("cache", exist_ok=True)
        with open(temp_gt_path, 'w') as f:
            json.dump(subset_json, f)
            
        try:
            coco_subset_gt = COCO(temp_gt_path)
            coco_dt = coco_subset_gt.loadRes(source_results)
            
            coco_eval = COCOeval(coco_subset_gt, coco_dt, 'bbox')
            coco_eval.params.imgIds = source_img_ids
            # Suppress standard output
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            
            map50 = coco_eval.stats[1]
            table.add_row(source, str(len(source_img_ids)), str(len(source_results)), f"{map50:.4f}")
            all_summaries.append((source, map50, len(source_img_ids)))
            
        except Exception as e:
            table.add_row(source, str(len(source_img_ids)), "Error", str(e))
        finally:
            if os.path.exists(temp_gt_path):
                os.remove(temp_gt_path)

    console.print(table)
    
    if all_summaries:
        best = max(all_summaries, key=lambda x: x[1])
        worst = min(all_summaries, key=lambda x: x[1])
        console.print(f"\n[bold green]Best source:[/bold green] {best[0]} (mAP@50 = {best[1]:.4f})")
        console.print(f"[bold red]Worst source:[/bold red] {worst[0]} (mAP@50 = {worst[1]:.4f})")

if __name__ == "__main__":
    evaluate_mAP_by_source()