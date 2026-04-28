"""
Anonymization Utilities (Pipeline 5)
=====================================
Optimized centralized logic for face anonymization including:
- Temporal Smoothing (One-Euro Filter)
- Distance-Adaptive Padding & Blur Strength
- Fast-Path vs. Masked-Path Rendering

Supported Modes:
- pixelate
- blur (Gaussian)
- pixelate_blur
- median
- solid_black
- solid_average (Mean color of the face)
- hybrid_strong (Pixelate -> Median -> Blur)

Supported Shapes:
- rect         (Fast Path)
- ellipse      (Heavy Path)
- rounded_rect (Heavy Path)

Performance Architecture:
- Fast Path (rect): Directly replaces the frame slice with the effected ROI. 
  Extremely efficient for high-resolution videos or low-power devices.
- Heavy Path (ellipse/rounded_rect): Generates a custom mask, applies 
  Gaussian feathering for soft edges, and performs alpha-blending. 
  Provides a premium, broadcast-quality look at the cost of higher CPU/GPU usage.
"""

import cv2
import numpy as np
import time
from typing import Tuple, Dict, Any


class OneEuroFilter:
    def __init__(self, freq: float, mincutoff: float = 1.0, beta: float = 0.0, dcutoff: float = 1.0):
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self.x_prev = None
        self.dx_prev = 0.0

    def _alpha(self, cutoff: float) -> float:
        te = 1.0 / self.freq
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float) -> float:
        if self.x_prev is None:
            self.x_prev = x
            return x
        
        # Calculate derivative
        dx = (x - self.x_prev) * self.freq
        edx = self.dx_prev + self._alpha(self.dcutoff) * (dx - self.dx_prev)
        self.dx_prev = edx
        
        # Calculate cutoff
        cutoff = self.mincutoff + self.beta * abs(edx)
        
        # Filter x
        ax = self._alpha(cutoff)
        x_filtered = self.x_prev + ax * (x - self.x_prev)
        self.x_prev = x_filtered
        return x_filtered


def expand_box(
    x1: int, y1: int, x2: int, y2: int, 
    img_w: int, img_h: int, 
    config: Dict[str, Any] = None
) -> Tuple[int, int, int, int]:
    """
    Expands a bounding box with optional dynamic padding based on face size.
    
    Args:
        x1, y1, x2, y2: Original bounding box coordinates.
        img_w, img_h: Frame dimensions.
        config: Dictionary containing:
            - BOX_PAD
            - DYNAMIC_PADDING
            - DYNAMIC_PAD_MIN
            - DYNAMIC_PAD_MAX
            - DYNAMIC_PAD_AREA_GAIN
            
    Returns:
        Tuple of (x1, y1, x2, y2) expanded coordinates.
    """
    if config is None:
        config = {}

    base_pad = config.get("BOX_PAD", 0.15)
    dynamic = config.get("DYNAMIC_PADDING", True)
    min_pad = config.get("DYNAMIC_PAD_MIN", 0.12)
    max_pad = config.get("DYNAMIC_PAD_MAX", 0.40)
    area_gain = config.get("DYNAMIC_PAD_AREA_GAIN", 0.70)
    bw = x2 - x1
    bh = y2 - y1

    effective_pad = base_pad
    if dynamic:
        # Small faces (low area_ratio) get more padding
        area_ratio = max(0.0, min(1.0, (bw * bh) / (img_w * img_h)))
        effective_pad = base_pad + area_gain * (area_ratio ** 0.5)
        effective_pad = max(min_pad, min(max_pad, effective_pad))

    nx1 = max(0, int(x1 - bw * effective_pad))
    ny1 = max(0, int(y1 - bh * effective_pad))
    nx2 = min(img_w, int(x2 + bw * effective_pad))
    ny2 = min(img_h, int(y2 + bh * effective_pad))

    return nx1, ny1, nx2, ny2


def _apply_pixelate(roi: np.ndarray, divisor: int, min_block: int) -> np.ndarray:
    """
    Applies pixelation effect to a region of interest (ROI).
    
    Args:
        roi: The BGR image region to pixelate.
        divisor: Controls the level of pixelation (higher = more pixelated).
        min_block: Minimum block size for pixelation.
        
    Returns:
        Pixelated ROI.
    """
    h, w = roi.shape[:2]
    scale = max(min_block, min(w, h) // max(1, divisor))
    small = cv2.resize(roi, (scale, scale), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _apply_blur(roi: np.ndarray, divisor: int, min_kernel: int, strength: float = 1.0) -> np.ndarray:
    """
    Applies Gaussian blur effect to a region of interest (ROI).
    
    Args:
        roi: The BGR image region to blur.
        divisor: Controls the level of blurring (higher = more blurred).
        min_kernel: Minimum kernel size for blurring.
        strength: Strength multiplier for blurring.
        
    Returns:
        Blurred ROI.
    """
    h, w = roi.shape[:2]
    # Non-linear scaling: larger faces get proportionally stronger blur
    base_k = min(w, h) // max(1, divisor)
    k = max(min_kernel, int(base_k * (1.0 + (base_k / 100.0)) * strength)) 
    if k % 2 == 0: k += 1
    return cv2.GaussianBlur(roi, (k, k), 0)


def _apply_median(roi: np.ndarray, divisor: int, min_kernel: int, strength: float = 1.0) -> np.ndarray:
    """
    Applies median filter effect to a region of interest (ROI).
    
    Args:
        roi: The BGR image region to apply median filter to.
        divisor: Controls the level of median filtering (higher = more filtered).
        min_kernel: Minimum kernel size for median filtering.
        strength: Strength multiplier for median filtering.
        
    Returns:
        Median filtered ROI.
    """
    h, w = roi.shape[:2]
    base_k = min(w, h) // max(1, divisor)
    k = max(min_kernel, int(base_k * (1.0 + (base_k / 100.0)) * strength))
    if k % 2 == 0: k += 1
    # Median kernel must be < 5 for some CV versions, but usually 1-31.
    k = min(k, 31)
    return cv2.medianBlur(roi, k)


def _apply_solid(roi: np.ndarray, mode: str) -> np.ndarray:
    """
    Applies solid color masking to a region of interest (ROI).
    
    Args:
        roi: The BGR image region to apply solid mask to.
        mode: The mode of solid mask: "solid_black" or "solid_average".
        
    Returns:
        Solid masked ROI.
    """
    if mode == "solid_black":
        return np.zeros_like(roi)
    elif mode == "solid_average":
        avg_color = cv2.mean(roi)[:3]
        res = np.empty_like(roi)
        res[:] = avg_color
        return res
    return roi


def _get_rounded_rect_mask(h: int, w: int, radius_ratio: float = 0.2) -> np.ndarray:
    """
    Generates a rounded rectangle mask for a region of interest (ROI).
    
    Args:
        h: Height of the mask.
        w: Width of the mask.
        radius_ratio: Ratio of corner radius to the smaller dimension of the mask.
        
    Returns:
        Rounded rectangle mask as a NumPy array.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    radius = int(min(w, h) * radius_ratio)
    
    # Draw central rectangles
    cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
    cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
    
    # Draw four corners
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    cv2.circle(mask, (w - radius, radius), radius, 255, -1)
    cv2.circle(mask, (radius, h - radius), radius, 255, -1)
    cv2.circle(mask, (w - radius, h - radius), radius, 255, -1)
    
    return mask


def apply_anonymization(
    frame: np.ndarray, 
    x1: int, y1: int, x2: int, y2: int,
    config: Dict[str, Any]
) -> None:
    """
    Optimized Anonymization Pipeline

    Args:
        frame: The BGR image frame to modify in-place.
        x1, y1, x2, y2: The expanded coordinates of the face.
        config: Dictionary containing effect parameters:
            - ANONYMIZATION_MODE
            - ANONYMIZATION_SHAPE
            - PIXELATE_DIVISOR / PIXELATE_MIN_BLOCK
            - BLUR_DIVISOR / BLUR_MIN_KERNEL
            - ELLIPSE_AXES_SCALE_X / Y
            - ELLIPSE_CENTER_Y_OFFSET
            - ELLIPSE_FEATHER
    """
    mode = config.get("ANONYMIZATION_MODE", "pixelate").lower()
    shape = config.get("ANONYMIZATION_SHAPE", "ellipse").lower()
    
    if mode == "none" or x1 >= x2 or y1 >= y2:
        return

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return

    # 1. Distance-Adaptive Calculator (Adaptive Parameters)
    px_div = config.get("PIXELATE_DIVISOR", 10)
    px_min = config.get("PIXELATE_MIN_BLOCK", 4)
    bl_div = config.get("BLUR_DIVISOR", 10)
    bl_min = config.get("BLUR_MIN_KERNEL", 15)
    bl_strength = config.get("BLUR_STRENGTH", 1.0)

    # 2. Effect Generation (Calculate effected ROI)
    effected = roi.copy()
    if mode == "pixelate":
        effected = _apply_pixelate(effected, px_div, px_min)
    elif mode == "blur":
        effected = _apply_blur(effected, bl_div, bl_min, bl_strength)
    elif mode == "pixelate_blur":
        effected = _apply_pixelate(effected, px_div, px_min)
        effected = _apply_blur(effected, bl_div, bl_min, bl_strength)
    elif mode == "median":
        effected = _apply_median(effected, bl_div, bl_min, bl_strength)
    elif mode.startswith("solid_"):
        effected = _apply_solid(effected, mode)
    elif mode == "hybrid_strong":
        effected = _apply_pixelate(effected, px_div, px_min)
        effected = _apply_median(effected, bl_div, bl_min, bl_strength)
        effected = _apply_blur(effected, bl_div, bl_min, bl_strength)

    # 3. Fast Path vs Heavy Path
    if shape == "rect":
        # Fast In-Place Update
        frame[y1:y2, x1:x2] = effected
        return

    # 4. Masked Path (Heavy Path for Ellipse/Rounded Rect)
    h, w = roi.shape[:2]
    if shape == "rounded_rect":
        mask = _get_rounded_rect_mask(h, w, radius_ratio=config.get("ROUNDED_RADIUS", 0.2))
    else: # Default: ellipse
        y_offset = config.get("ELLIPSE_CENTER_Y_OFFSET", 0.0)
        scale_x = config.get("ELLIPSE_AXES_SCALE_X", 0.95)
        scale_y = config.get("ELLIPSE_AXES_SCALE_Y", 1.00)
        center = (w // 2, max(0, min(h - 1, int(h * (0.5 + y_offset)))))
        axes = (max(1, min(w // 2, int((w / 2) * scale_x))), max(1, min(h // 2, int((h / 2) * scale_y))))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)

    # Feather + Alpha Blend
    feather = config.get("ELLIPSE_FEATHER", 9)
    if feather > 0:
        if feather % 2 == 0: feather += 1
        mask = cv2.GaussianBlur(mask, (feather, feather), 0)

    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    blended = (effected.astype(np.float32) * alpha) + (roi.astype(np.float32) * (1.0 - alpha))
    frame[y1:y2, x1:x2] = blended.astype(roi.dtype)
