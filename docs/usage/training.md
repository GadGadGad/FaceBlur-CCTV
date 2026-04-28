# Training Guide

This guide explains how to train and evaluate the various head detection models supported by this project. Most models follow a **Two-Phase Training** strategy to achieve optimal performance on custom datasets.

---

## The Two-Phase Strategy

To prevent catastrophic forgetting and ensure stable convergence, we use a two-phase approach:

1.  **Phase 1 (Frozen Backbone)**: Only the detection head and transformer layers are trained. This allows the model to adapt its high-level features to the "head" class without corrupting the pretrained backbone.
2.  **Phase 2 (Full Fine-Tuning)**: The entire model is unfrozen. A significantly lower learning rate is used for the backbone to fine-tune the feature extraction for your specific domain (e.g., CCTV footage).

---

## RT-DETRv4 & DEIMv2

These models use a unified training script that automatically manages both phases.

### Basic Training
```bash
# Start full two-phase training
uv run python src/train_rtdetrv4.py
uv run python src/train_deimv2.py
```

### Resume/Skip Options
*   **Resume**: Use `--resume` to continue a crashed run.
*   **Skip Phase 1**: Use `--skip-phase1` if you already have a stage-1 checkpoint or are fine-tuning directly from COCO.
```bash
uv run python src/train_rtdetrv4.py --resume outputs/rtv4_hgnetv2_s_head/phase2_full/checkpoint_0050.pth --skip-phase1
```

### Evaluation (COCO Metrics)
```bash
uv run python src/train_rtdetrv4.py --test-only --resume outputs/rtv4_hgnetv2_s_head/phase2_full/best.pth
```

---

## RF-DETR

RF-DETR uses a dedicated training script and a separate evaluation utility.

### Training
Configure your settings in `configs/rfdetr.yaml` and run:
```bash
uv run python rf-detr/train_rfdetr.py
```

### Evaluation
Use the `src/evaluate_rfdetr.py` script for detailed metrics:
```bash
uv run python src/evaluate_rfdetr.py \
    --weights outputs/rf-detr-small_head/checkpoint_best_regular.pth \
    --ann rf_dataset/valid/_annotations.coco.json \
    --img rf_dataset/valid \
    --classes 1 \
    --size 640 \
    --conf 0.001
```

---

## YOLO (Ultralytics) - Abandoned because License Issue

YOLO training is managed via the Ultralytics framework but follows the same two-phase logic.

### Training
```bash
uv run python src/train_yolo.py
```

---

## Dataset Debugging

To see how well your model performs on specific sub-datasets (e.g., different camera sources), use the source-based evaluation script:
```bash
uv run python src/debug_mAP_by_source.py
```

---

## Important Notes
*   **Tuning vs Resume**: Use `--tuning` (or `-t`) when starting from a model with a different number of classes. Use `--resume` (or `-r`) when the architecture matches exactly.
*   **Environment Variables**: You can override the default YAML config path using:
    *   `FACEBLUR_RTDETRV4_CONFIG`
    *   `FACEBLUR_DEIMV2_CONFIG`
    *   `FACEBLUR_YOLO_CONFIG`
