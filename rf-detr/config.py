from pathlib import Path
import os

import yaml


def _load_config() -> dict:
    default_path = Path(__file__).resolve().parents[1] / "configs" / "rfdetr.yaml"
    config_path = Path(os.environ.get("FACEBLUR_RFDETR_CONFIG", default_path)).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"RF-DETR config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise TypeError(f"RF-DETR config must be a YAML mapping: {config_path}")

    return data


class AppConfig:
    """Centralized configuration for RF-DETR Two-Phase Fine-Tuning loaded from YAML."""

    _CONFIG = _load_config()

    DATASET_DIR = _CONFIG["DATASET_DIR"]
    OUTPUT_DIR = _CONFIG["OUTPUT_DIR"]
    NUM_CLASSES = _CONFIG["NUM_CLASSES"]
    MODEL_SIZE = _CONFIG["MODEL_SIZE"]
    TUNING_CHECKPOINT = _CONFIG.get("TUNING_CHECKPOINT")
    FREEZE_EPOCHS = _CONFIG["FREEZE_EPOCHS"]
    LR_HEAD = _CONFIG["LR_HEAD"]
    LR_BACKBONE = _CONFIG["LR_BACKBONE"]
    WARMUP_EPOCHS = _CONFIG["WARMUP_EPOCHS"]
    TOTAL_EPOCHS = _CONFIG["TOTAL_EPOCHS"]
    BATCH_SIZE_FREEZE = _CONFIG["BATCH_SIZE_FREEZE"]
    BATCH_SIZE_UNFREEZE = _CONFIG["BATCH_SIZE_UNFREEZE"]
    GRAD_ACCUM_STEPS = _CONFIG["GRAD_ACCUM_STEPS"]
    RESOLUTION = _CONFIG["RESOLUTION"]
    WEIGHT_DECAY = _CONFIG["WEIGHT_DECAY"]
    USE_EMA = _CONFIG["USE_EMA"]
    AMP = _CONFIG["AMP"]
    EARLY_STOP_PATIENCE = _CONFIG["EARLY_STOP_PATIENCE"]
    EARLY_STOP_MIN_DELTA = _CONFIG["EARLY_STOP_MIN_DELTA"]
    AUG_CONFIG = _CONFIG["AUG_CONFIG"]