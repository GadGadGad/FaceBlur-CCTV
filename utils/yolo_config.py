#!/usr/bin/env python3
from pathlib import Path
import os

import yaml


def _load_config() -> dict:
    default_path = Path(__file__).resolve().parents[1] / "configs" / "yolo.yaml"
    config_path = Path(os.environ.get("FACEBLUR_YOLO_CONFIG", default_path)).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"YOLO config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise TypeError(f"YOLO config must be a YAML mapping: {config_path}")

    return data


class AppConfig:
    """Centralized configuration for YOLO two-phase fine-tuning loaded from YAML."""

    _CONFIG = _load_config()

    DATASET_YAML = _CONFIG["DATASET_YAML"]
    OUTPUT_DIR = _CONFIG["OUTPUT_DIR"]
    MODEL_SIZE = _CONFIG["MODEL_SIZE"]
    NUM_CLASSES = _CONFIG["NUM_CLASSES"]
    IMAGE_SIZE = _CONFIG["IMAGE_SIZE"]
    BATCH_SIZE = _CONFIG["BATCH_SIZE"]
    GRAD_ACCUM = _CONFIG["GRAD_ACCUM"]
    EPOCHS_PHASE1 = _CONFIG["EPOCHS_PHASE1"]
    EPOCHS_PHASE2 = _CONFIG["EPOCHS_PHASE2"]
    TOTAL_EPOCHS = EPOCHS_PHASE1 + EPOCHS_PHASE2
    LR_HEAD = _CONFIG["LR_HEAD"]
    LR_FULL = _CONFIG["LR_FULL"]
    WEIGHT_DECAY = _CONFIG["WEIGHT_DECAY"]
    PATIENCE = _CONFIG["PATIENCE"]
    USE_AMP = _CONFIG["USE_AMP"]
    FREEZE_LAYERS = _CONFIG["FREEZE_LAYERS"]
    AUG_CONFIG = _CONFIG["AUG_CONFIG"]
