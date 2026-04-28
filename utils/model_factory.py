"""
Unified Model Factory for Face Detection
========================================
Provides a consistent interface for loading and running inference across 
different model families (YOLO, RT-DETR, RF-DETR, DEIMv2).
"""

import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
from typing import Tuple, List, Dict, Any


class ModelWrapper:
    """Base class for model wrappers to ensure a consistent interface."""
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"

    def detect(self, frame_bgr: np.ndarray, conf_thres: float) -> np.ndarray:
        """
        Runs detection on a BGR frame.
        Returns: np.ndarray of shape [N, 5] (x1, y1, x2, y2, conf)
        """
        raise NotImplementedError


class YOLOWrapper(ModelWrapper):
    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__(device)
        from ultralytics import YOLO
        self.model = YOLO(model_path)

    def detect(self, frame_bgr: np.ndarray, conf_thres: float) -> np.ndarray:
        results = self.model.predict(frame_bgr, conf=conf_thres, verbose=False)[0]
        if results.boxes is None:
            return np.empty((0, 5))
        
        # Extract [x1, y1, x2, y2, conf]
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        return np.column_stack([boxes, scores])


class RFDETRWrapper(ModelWrapper):
    def __init__(self, model_path: str, num_classes: int = 1, device: str = "cuda"):
        super().__init__(device)
        # Add RF-DETR to path
        rfdetr_root = Path(__file__).resolve().parents[1] / "rf-detr"
        if str(rfdetr_root) not in sys.path:
            sys.path.insert(0, str(rfdetr_root))
            
        from rfdetr import RFDETRSmall
        self.model = RFDETRSmall(pretrain_weights=model_path, num_classes=num_classes, device=self.device)
        self.model.optimize_for_inference()

    def detect(self, frame_bgr: np.ndarray, conf_thres: float) -> np.ndarray:
        detections = self.model.predict(frame_bgr, threshold=conf_thres)
        if detections is None or len(detections) == 0:
            return np.empty((0, 5))
        
        # RF-DETR returns a SV-style Detections object
        boxes = detections.xyxy
        scores = detections.confidence
        return np.column_stack([boxes, scores])


class RTDETRv4Wrapper(ModelWrapper):
    """Wrapper for both RT-DETRv4 and DEIMv2 as they share the same architecture."""
    def __init__(self, config_path: str, checkpoint_path: str, model_root_name: str, device: str = "cuda"):
        super().__init__(device)
        self.root = Path(__file__).resolve().parents[1] / model_root_name
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        
        from engine.core import YAMLConfig
        
        # Fix for relative paths inside the config
        cfg_path = Path(config_path)
        if not cfg_path.is_absolute():
            cfg_path = self.root / cfg_path
            
        cfg = YAMLConfig(str(cfg_path))
        
        # Disable backbone pretrain loading (we use local checkpoint)
        if 'HGNetv2' in cfg.yaml_cfg:
            cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        elif 'PResNet' in cfg.yaml_cfg:
            cfg.yaml_cfg['PResNet']['pretrained'] = False

        self.model = cfg.model
        self.postprocessor = cfg.postprocessor
        
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "ema" in checkpoint and "module" in checkpoint["ema"]:
            state_dict = checkpoint["ema"]["module"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
            
        # Clean module prefix
        cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
        self.model.load_state_dict(cleaned, strict=False)
        self.model = self.model.to(self.device).eval()
        self.postprocessor = self.postprocessor.to(self.device).eval()
        
        self.transform = T.Compose([
            T.Resize((640, 640)), # Default, can be dynamic later if needed
            T.ToTensor(),
        ])

    def detect(self, frame_bgr: np.ndarray, conf_thres: float) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            orig_sizes = torch.tensor([[w, h]], device=self.device)
            results = self.postprocessor(outputs, orig_sizes)

        if not results:
            return np.empty((0, 5))

        res = results[0]
        scores = res["scores"].cpu().numpy()
        boxes = res["boxes"].cpu().numpy()
        
        # Filter by threshold
        mask = scores >= conf_thres
        return np.column_stack([boxes[mask], scores[mask]])


def get_model(config: Dict[str, Any]) -> ModelWrapper:
    """Factory function to return the correct model wrapper based on config."""
    model_family = config.get("MODEL_FAMILY", "rtdetrv4").lower()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_family == "yolo":
        return YOLOWrapper(config["MODEL_PATH"], device=device)
    elif model_family == "rfdetr":
        return RFDETRWrapper(config["MODEL_PATH"], config.get("NUM_CLASSES", 1), device=device)
    elif model_family in ["rtdetrv4", "deimv2", "dfine"]:
        root_name = "RT-DETRv4" if model_family == "rtdetrv4" else "DEIMv2"
        return RTDETRv4Wrapper(config["MODEL_CONFIG"], config["MODEL_CHECKPOINT"], root_name, device=device)
    else:
        raise ValueError(f"Unknown model family: {model_family}")
