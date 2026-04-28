"""
Utility functions for loading and merging configuration files for face anonymization model heads.
"""

import os
from copy import deepcopy
from pathlib import Path

import yaml

COMMON_HEAD_CONFIG_DEFAULTS = {
    "CONF_THRES": 0.4,
    "ANONYMIZATION_MODE": "pixelate",
    "ANONYMIZATION_SHAPE": "ellipse",
    "ELLIPSE_AXES_SCALE_X": 0.95,
    "ELLIPSE_AXES_SCALE_Y": 1.00,
    "ELLIPSE_CENTER_Y_OFFSET": 0.00,
    "ELLIPSE_FEATHER": 9,
    "PIXELATE": True,
    "PIXELATE_MIN_BLOCK": 4,
    "PIXELATE_DIVISOR": 10,
    "BLUR_MIN_KERNEL": 15,
    "BLUR_DIVISOR": 10,
    "TEMPORAL_BUFFER_FRAMES": 0,
    "DRAW_BOX": True,
    "BOX_COLOR": [0, 255, 0],
    "BOX_THICKNESS": 2,
    "TEXT_SCALE": 0.5,
    "TEXT_THICKNESS": 1,
    "BOX_PAD": 0.15,
    "DYNAMIC_PADDING": True,
    "DYNAMIC_PAD_MIN": 0.12,
    "DYNAMIC_PAD_MAX": 0.40,
    "DYNAMIC_PAD_AREA_GAIN": 0.70,
    "TRACKER": {
        "track_thresh": 0.5,
        "track_buffer": 30,
        "match_thresh": 0.8,
        "aspect_ratio_thresh": 1.6,
        "min_box_area": 10,
        "mot20": False,
    },
}


def _merge_dict(base: dict, override: dict) -> dict:
    """Recursively merge two dictionaries.

    Args:
        base: The base dictionary to merge into.
        override: The dictionary containing overrides.

    Returns:
        A new dictionary with merged values.
    """
    # Create a copy of base to avoid mutating the original dictionary
    merged = dict(base)
    for key, value in override.items():
        # If both values are dictionaries, merge them recursively
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            # Otherwise, the override value takes precedence
            merged[key] = value
    return merged


def load_config_with_base(
    default_path: Path, env_var: str, config_label: str
) -> dict:
    """Load a YAML configuration file, optionally merging it with a base configuration.

    The configuration file can specify a 'BASE_CONFIG' key pointing to another YAML file.
    The path can be overridden by an environment variable.

    Args:
        default_path: Default path to the configuration file.
        env_var: Environment variable name that can override the default path.
        config_label: Label used in error messages.

    Returns:
        The loaded and merged configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file or base configuration file is not found.
        TypeError: If the configuration file is not a valid YAML mapping.
    """
    # 1. Resolve the primary config path (Priority: Env Var > Default Path)
    config_path = Path(os.environ.get(env_var, default_path)).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(
            f"{config_label} config file not found: {config_path}"
        )

    # 2. Load the primary config
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise TypeError(
            f"{config_label} config must be a YAML mapping: {config_path}"
        )

    # 3. Check for inheritance (BASE_CONFIG)
    base_config_value = data.pop("BASE_CONFIG", None)
    if base_config_value:
        # Resolve base config path relative to the primary config's directory
        base_config_path = Path(base_config_value).expanduser()
        if not base_config_path.is_absolute():
            base_config_path = (config_path.parent / base_config_path).resolve()

        if not base_config_path.exists():
            raise FileNotFoundError(
                f"Base config file not found: {base_config_path}"
            )

        # Load base config
        with base_config_path.open("r", encoding="utf-8") as f:
            base_data = yaml.safe_load(f) or {}

        if not isinstance(base_data, dict):
            raise TypeError(
                f"Base config must be a YAML mapping: {base_config_path}"
            )

        # 4. Merge base config with the primary config (primary overrides base)
        data = _merge_dict(base_data, data)

    return data


def with_common_defaults(
    config: dict, overrides: dict | None = None
) -> dict:
    """Apply common default values to a configuration dictionary.

    This function ensures that all required keys for the anonymization 
    pipeline are present, even if not specified in the YAML.

    Args:
        config: The input configuration dictionary (loaded from YAML).
        overrides: Optional dictionary of defaults to override before applying to config.

    Returns:
        A configuration dictionary with all default values populated.
    """
    # Start with a fresh copy of the hardcoded defaults
    defaults = deepcopy(COMMON_HEAD_CONFIG_DEFAULTS)
    
    # If specific dynamic overrides are provided, apply them to the defaults first
    if overrides:
        defaults = _merge_dict(defaults, overrides)
    
    # Finally, merge the user-provided config over the defaults
    return _merge_dict(defaults, config)