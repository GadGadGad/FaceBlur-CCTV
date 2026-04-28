# RT-DETRv4 (D-FINE) & RF-DETR Guide

This guide contains all commands needed for training, testing, and running inference on your FaceBlur project.
This guide is created by: Gad. In order not to forget common commands :D.

---

## 1. RT-DETRv4 (D-FINE) - Recommended

### Train (Phase 1 & Phase 2)
The script automatically handles the two-phase training (Freezing -> Unfreezing).
```bash
source faceblur/bin/activate && uv run --active python src/train_rtdetrv4.py
```

### Resume Training
If interrupted, use the `--resume` flag:
```bash
source faceblur/bin/activate && uv run --active python src/train_rtdetrv4.py --resume outputs/rtv4_hgnetv2_s_head/phase2_full/last.pth --skip-phase1
```

### Benchmark Official Weights (2-Class)
```bash
source faceblur/bin/activate && uv run --active python RT-DETRv4/train.py \
    -c RT-DETRv4/configs/rtv4/test_2classes.yml \
    -r weights/pretrained_crowdhuman/best_stg2.pth \
    --test-only
```

### Test Head-Only Accuracy (CrowdHuman)
Use this to see how your trained model performs on a general public dataset.
```bash
source faceblur/bin/activate && uv run --active python RT-DETRv4/train.py \
    -c RT-DETRv4/configs/rtv4/test_crowdhuman.yml \
    -r outputs/rtv4_hgnetv2_s_head/phase2_full/best.pth \
    --test-only
```

### Test Head-Only Accuracy (rf_dataset)
Use this to evaluate your trained model on your custom `rf_dataset` validation split.
```bash
source faceblur/bin/activate && uv run --active python RT-DETRv4/train.py \
    -c RT-DETRv4/configs/rtv4/rtv4_hgnetv2_s_head.yml \
    -r outputs/rtv4_hgnetv2_s_head/phase2_full/last.pth \
    --test-only \
    -u val_dataloader.dataset.img_folder=rf_dataset/valid \
       val_dataloader.dataset.ann_file=rf_dataset/valid/_annotations.coco.json
```

### Benchmark Official Weights (rf_dataset)
Use this to see how the official pretrained weights perform on your custom data.
```bash
source faceblur/bin/activate && uv run --active python RT-DETRv4/train.py \
    -c RT-DETRv4/configs/rtv4/test_2classes.yml \
    -t weights/pretrained_crowdhuman/best_stg2.pth \
    --test-only \
    -u val_dataloader.dataset.img_folder=rf_dataset/valid \
       val_dataloader.dataset.ann_file=rf_dataset/valid/_annotations.coco.json \
       val_dataloader.total_batch_size=8
```

### Video Inference
```bash
source faceblur/bin/activate && FACEBLUR_CONFIG=configs/rtdetrv4_head.yaml uv run --active python inference_video.py
```
*(Switch models by changing the `FACEBLUR_CONFIG` environment variable)*

---

## 2. RF-DETR

### Train (Phase 1 & Phase 2)
The script uses `configs/rfdetr.yaml` for all settings.
```bash
source faceblur/bin/activate && uv run --active python rf-detr/train_rfdetr.py
```

### Benchmark / Evaluate (Official/CrowdHuman)
Use the dedicated evaluation script for RF-DETR metrics.
```bash
source faceblur/bin/activate && uv run --active python src/evaluate_rfdetr.py \
    --weights weights/pretrained_crowdhuman/checkpoint_best_total.pth \
    --ann data/CrowdHuman/val_2class.json \
    --img data/CrowdHuman/Images \
    --classes 2 \
    --size 512 \
    --conf 0.001
```

### Test Head-Only Accuracy (CrowdHuman)
Use this to see how your trained model performs on a general public dataset.
```bash
source faceblur/bin/activate && uv run --active python src/evaluate_rfdetr.py \
    --weights outputs/rf-detr-small_head/checkpoint_best_regular.pth \
    --ann data/CrowdHuman/val_head_only.json \
    --img data/CrowdHuman/Images \
    --classes 1 \
    --size 512 \
    --conf 0.001
```

### Benchmark / Evaluate (rf_dataset)
Use this to evaluate your trained RF-DETR model on your custom data.
```bash
source faceblur/bin/activate && uv run --active python src/evaluate_rfdetr.py \
    --weights outputs/rf-detr-small_head/checkpoint_best_regular.pth \
    --ann rf_dataset/valid/_annotations.coco.json \
    --img rf_dataset/valid \
    --classes 1 \
    --size 640 \
    --conf 0.001
```

### Benchmark Official Weights (rf_dataset)
Use this to see how the official RF-DETR weights perform on your custom data.
```bash
source faceblur/bin/activate && uv run --active python src/evaluate_rfdetr.py \
    --weights weights/pretrained_crowdhuman/checkpoint_best_total.pth \
    --ann rf_dataset/valid/_annotations.coco.json \
    --img rf_dataset/valid \
    --classes 2 \
    --size 512 \
    --conf 0.001
```

### Video Inference
```bash
source faceblur/bin/activate && FACEBLUR_CONFIG=configs/rfdetr_head.yaml uv run --active python inference_video.py
```

---

## 3. Configuration Setup
*   **Main Config**: `configs/rtdetrv4.yaml` (Edit this to change LRs, epochs, or checkpoints).
*   **Weights**: Located in `weights/pretrained_crowdhuman/`.
*   **Data**: Located in `rf_dataset/` and `data/CrowdHuman/`.

---

## Important Notes
*   **Color Space**: Always ensure inference uses **RGB**. `src/evaluate_rfdetr.py` and `src/inference_video.py` are already updated to handle this.
*   **Tuning vs Resume**: Use `-t` (Tuning) when switching class counts (e.g. 2-class weight to 1-class task). Use `-r` (Resume) when the architecture matches exactly.
