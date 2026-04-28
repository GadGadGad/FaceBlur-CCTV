#!/usr/bin/env python3
"""
Plotting utilities for RT-DETRv4 / DEIMv2 training logs and COCO evaluation.

Generates:
- results.csv (YOLO-style metrics format)
- results.png (loss + mAP curves)
- PR / F1 / P / R curves from COCOeval
"""

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycocotools.cocoeval import COCOeval


# Constants
FIGSIZE_CURVES = (8, 6)
FIGSIZE_RESULTS = (12, 8)
DPI = 300

# COCOeval precision shape indices
IOU_IDX = 0      # IoU = 0.50
CAT_IDX = 0      # First (and only) class
AREA_IDX = 0     # All areas
MDET_IDX = 2     # maxDets = 100

def parse_log_and_plot_results(log_txt_path: str | Path, output_dir: str | Path) -> None:
    """
    Parse JSON-per-line training log from RT-DETRv4/DEIMv2 and generate
    YOLO-compatible results.csv + summary plot.

    Args:
        log_txt_path: Path to log.txt file (JSON lines).
        output_dir: Directory to save results.csv and results.png.
    """
    log_file = Path(log_txt_path)
    if not log_file.exists():
        return

    # Load JSON lines
    data = []
    with open(log_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except Exception:
                    continue

    if not data:
        return

    df = pd.DataFrame(data)
    csv_mapping = {}

    # Epoch
    if "epoch" in df.columns:
        csv_mapping["epoch"] = df["epoch"]

    # Losses
    if "train_loss_bbox" in df.columns:
        csv_mapping["train/box_loss"] = df["train_loss_bbox"]
    if "train_loss_fgl" in df.columns:
        csv_mapping["train/cls_loss"] = df["train_loss_fgl"]
    if "train_loss_giou" in df.columns:
        csv_mapping["train/giou_loss"] = df["train_loss_giou"]

    # Metrics from COCO eval
    if "test_coco_eval_bbox" in df.columns:
        metrics = np.array(df["test_coco_eval_bbox"].tolist())
        if metrics.shape[1] >= 12:
            csv_mapping["metrics/mAP50-95(B)"] = metrics[:, 0]
            csv_mapping["metrics/mAP50(B)"] = metrics[:, 1]
            csv_mapping["metrics/AR100(B)"] = metrics[:, 8]
            # Approximations
            csv_mapping["metrics/precision(B)"] = metrics[:, 1]
            csv_mapping["metrics/recall(B)"] = metrics[:, 8]

    # Learning rate
    if "train_lr" in df.columns:
        csv_mapping["lr/pg0"] = df["train_lr"]

    # Save CSV
    out_df = pd.DataFrame(csv_mapping)
    csv_path = Path(output_dir) / "results.csv"
    out_df.to_csv(csv_path, index=False)

    # Plot summary
    _plot_training_summary(out_df, output_dir)


def _plot_training_summary(df: pd.DataFrame, output_dir: Path) -> None:
    """
    Internal helper to generate the 2x2 summary plot.

    Args:
        df: DataFrame containing training data.
        output_dir: Directory to save the plot.
    """
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_RESULTS)
    axes = axes.flatten()

    # Train losses
    ax = axes[0]
    for col, label in [
        ("train/box_loss", "train/box_loss"),
        ("train/cls_loss", "train/cls_loss"),
    ]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label)
    ax.set_title("Train Losses")
    ax.legend()

    # Validation mAP
    ax = axes[1]
    for col, label in [
        ("metrics/mAP50(B)", "mAP@50"),
        ("metrics/mAP50-95(B)", "mAP@50-95"),
    ]:
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=label)
    ax.set_title("Validation mAP")
    ax.legend()

    # Learning rate
    ax = axes[2]
    if "lr/pg0" in df.columns:
        ax.plot(df["epoch"], df["lr/pg0"], label="LR")
    ax.set_title("Learning Rate")
    ax.legend()

    # Hide unused subplot
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(Path(output_dir) / "results.png", dpi=DPI)
    plt.close()


def plot_curves_from_coco(coco_eval: Optional[COCOeval], output_dir: str | Path) -> None:
    """
    Generate standard COCO evaluation curves from a COCOeval object.

    Saves:
        - PR_curve.png
        - F1_curve.png
        - P_curve.png
        - R_curve.png

    Args:
        coco_eval: COCOeval instance after evaluation.
        output_dir: Output directory for curve images.
    """
    if (
        coco_eval is None
        or not hasattr(coco_eval, "eval")
        or "precision" not in coco_eval.eval
    ):
        return

    precisions = coco_eval.eval["precision"]
    scores = coco_eval.eval["scores"]

    try:
        # Extract data for IoU=0.5, class=0, all areas, maxDets=100
        p = precisions[IOU_IDX, :, CAT_IDX, AREA_IDX, MDET_IDX]
        c = scores[IOU_IDX, :, CAT_IDX, AREA_IDX, MDET_IDX]
        r = np.linspace(0.0, 1.0, len(p))

        # Filter invalid entries
        valid = p > -1
        p = p[valid]
        r = r[valid]
        c = c[valid]

        if len(p) == 0:
            return

        f1 = 2 * p * r / (p + r + 1e-16)

        # Sort by confidence
        sort_idx = np.argsort(c)
        c_sorted = c[sort_idx]
        p_sorted = p[sort_idx]
        r_sorted = r[sort_idx]
        f1_sorted = f1[sort_idx]

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        _save_pr_curve(p, r, out_path)
        _save_f1_curve(f1_sorted, c_sorted, out_path)
        _save_p_curve(p_sorted, c_sorted, out_path)
        _save_r_curve(r_sorted, c_sorted, out_path)

    except Exception as e:
        print(f"Error plotting COCO curves: {e}")


def _save_pr_curve(p: np.ndarray, r: np.ndarray, out_path: Path) -> None:
    """Save Precision-Recall curve."""
    plt.figure(figsize=FIGSIZE_CURVES)
    plt.plot(r, p, lw=2, color="blue", label="PR Curve (IoU=0.50)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xlim(0, 1.05)
    plt.ylim(0, 1.05)
    plt.savefig(out_path / "PR_curve.png", dpi=DPI)
    plt.close()


def _save_f1_curve(f1: np.ndarray, c: np.ndarray, out_path: Path) -> None:
    """Save F1-Confidence curve."""
    plt.figure(figsize=FIGSIZE_CURVES)
    plt.plot(c, f1, lw=2, color="green", label="F1 Score")
    plt.xlabel("Confidence")
    plt.ylabel("F1 Score")
    plt.title("F1-Confidence Curve")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.05)
    plt.savefig(out_path / "F1_curve.png", dpi=DPI)
    plt.close()


def _save_p_curve(p: np.ndarray, c: np.ndarray, out_path: Path) -> None:
    """Save Precision-Confidence curve."""
    plt.figure(figsize=FIGSIZE_CURVES)
    plt.plot(c, p, lw=2, color="blue", label="Precision")
    plt.xlabel("Confidence")
    plt.ylabel("Precision")
    plt.title("Precision-Confidence Curve")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.05)
    plt.savefig(out_path / "P_curve.png", dpi=DPI)
    plt.close()


def _save_r_curve(r: np.ndarray, c: np.ndarray, out_path: Path) -> None:
    """Save Recall-Confidence curve."""
    plt.figure(figsize=FIGSIZE_CURVES)
    plt.plot(c, r, lw=2, color="red", label="Recall")
    plt.xlabel("Confidence")
    plt.ylabel("Recall")
    plt.title("Recall-Confidence Curve")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xlim(0, 1.0)
    plt.ylim(0, 1.05)
    plt.savefig(out_path / "R_curve.png", dpi=DPI)
    plt.close()