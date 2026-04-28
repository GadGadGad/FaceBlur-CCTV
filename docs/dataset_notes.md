# Dataset Version Log

## [v1.0] - 2026-04-28
**Status**: Zipped and ready for Drive upload (`faceblur_cctv_dataset_v1.zip`)

### Composition
*   **Total Images**: 23,167 (filtered CCTV data samples)
*   **Target Classes**: 1 (Head)
*   **Format**: COCO JSON (for RT-DETR/RF-DETR) and YOLO TXT (for YOLO26)
*   **Split Ratio**: 90% Train / 5% Valid / 5% Test

### Structure
```
cctv_dataset/
├── train/          # 20,850 images
│   └── _annotations.coco.json
├── valid/          # 1,158 images
│   └── _annotations.coco.json
└── test/           # 1,159 images
    └── _annotations.coco.json
```

### Notes
- This dataset is optimized for "Head-Only" detection.
- All original "Person" labels were removed or filtered out to focus on facial privacy.
- Includes a mix of different angles CCTV data.

## [v2.0] - Pending
### Composition
*   **Total Images**: Pending (Estimated: >23,167 + crowdhuman samples)
*   **Target Classes**: 1 (Head)
*   **Format**: COCO JSON (for RT-DETR/RF-DETR) and YOLO TXT (for YOLO26)
*   **Split Ratio**: 90% Train / 5% Valid / 5% Test

### Structure
```
cctv_dataset/
├── train/          # 20,850 images
│   └── _annotations.coco.json
├── valid/          # 1,158 images
│   └── _annotations.coco.json
└── test/           # 1,159 images
    └── _annotations.coco.json
```

### Notes
- This dataset is optimized for "Head-Only" detection.
- All original "Person" labels were removed or filtered out to focus on facial privacy.
- Includes a mix of high-angle CCTV and CrowdHuman data.