# Inference Guide

This guide explains how to run the face anonymization pipeline on video files using the pretrained model "heads."

---

## How it Works

The inference pipeline consists of four major components working in series:
1.  **Detection**: A SOTA model (YOLO, RF-DETR, or RT-DETRv4) identifies head bounding boxes in each frame.
2.  **Tracking**: ByteTrack algorithm assigns consistent IDs to faces across frames to ensure smooth anonymization.
3.  **Expansion**: Bounding boxes are dynamically padded to ensure the entire head/hair area is covered.
4.  **Anonymization**: The pixels within the detected area are modified using pixelation or Gaussian blur.

---

## Running Inference

### Quick Start
To run the unified pipeline, specify your config file via the `FACEBLUR_CONFIG` environment variable:

```bash
# For RT-DETRv4 (Recommended)
FACEBLUR_CONFIG=configs/rtdetrv4_head.yaml uv run python inference_video.py

# For RF-DETR
FACEBLUR_CONFIG=configs/rfdetr_head.yaml uv run python inference_video.py

# For YOLO
FACEBLUR_CONFIG=configs/yolo_head.yaml uv run python inference_video.py
```

---

## Configuration

The system uses a hierarchical configuration system. Settings are merged in this order:
1.  **`configs/head_common.yaml`**: Global defaults for all models.
2.  **`configs/*_head.yaml`**: Model-specific overrides (e.g., input video path, checkpoint path).

### Common Overrides
You will most frequently edit the model-specific YAML file to change your input/output:

```yaml
VIDEO_PATH: "path/to/my_video.mp4"
OUTPUT_PATH: "path/to/anonymized_video.mp4"
MODEL_CHECKPOINT: "outputs/my_model/best.pth"
```

### Anonymization Modes
You can change the effect in `configs/head_common.yaml`:
*   `ANONYMIZATION_MODE: pixelate` (Blocky look)
*   `ANONYMIZATION_MODE: blur` (Smooth Gaussian blur)
*   `ANONYMIZATION_SHAPE: ellipse` (Circular area - recommended for faces)
*   `ANONYMIZATION_SHAPE: rect` (Full bounding box)

---

## ⏱Tracking & Temporal Buffering

If the detector misses a face for a few frames (e.g., due to extreme profile views), the tracker can keep the area anonymized using the last known position.

*   **`TEMPORAL_BUFFER_FRAMES`**: Set this to `3-5` in `head_common.yaml` to prevent "flickering" where a face briefly reveals itself during a missed detection.

---

## Visual Debugging
If you want to see the detection boxes and tracking IDs for debugging:
*   Set `DRAW_BOX: true` in `head_common.yaml`.
*   The video output will include green outlines and unique ID numbers for each face.
