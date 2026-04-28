#!/usr/bin/env python3
import os
import torch
import logging
from pathlib import Path
from ultralytics import YOLO
from typing import Optional
from utils.yolo_config import AppConfig as Cfg

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("YOLO-TwoPhase")

def log_gpu_memory(prefix: str = ""):
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1024**3
        reserv = torch.cuda.memory_reserved(i) / 1024**3
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        log.info(f"{prefix}GPU[{i}] {torch.cuda.get_device_name(i)}: "
                 f"alloc={alloc:.1f}GB reserved={reserv:.1f}GB total={total:.1f}GB")


def _resolve_phase1_best_path(model: YOLO, output_dir: Path) -> Path:
    """Resolve phase-1 checkpoint from actual trainer output directory."""
    trainer = getattr(model, "trainer", None)
    save_dir = Path(getattr(trainer, "save_dir", "")) if trainer else Path()
    checked_paths = []

    if save_dir:
        best = save_dir / "weights" / "best.pt"
        checked_paths.append(best)
        if best.exists():
            return best

    # Fallbacks for environments where runs_dir/project handling differs.
    fallback_candidates = [
        output_dir / "phase1_freeze" / "weights" / "best.pt",
        Path("runs") / "detect" / output_dir.name / "phase1_freeze" / "weights" / "best.pt",
        Path("runs") / "detect" / "phase1_freeze" / "weights" / "best.pt",
    ]
    for candidate in fallback_candidates:
        checked_paths.append(candidate)
        if candidate.exists():
            return candidate

    checked = "\n  - ".join(str(p.resolve()) for p in checked_paths)
    raise FileNotFoundError(
        "Could not find phase-1 checkpoint (best.pt). Checked:\n"
        f"  - {checked}"
    )

def main(resume: Optional[str] = None):
    output_dir = Path(Cfg.OUTPUT_DIR).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log.info("═" * 60)
    log.info("YOLO Two-Phase Fine-Tuning for Head Detection")
    log.info(f"Model: {Cfg.MODEL_SIZE} | ImgSize: {Cfg.IMAGE_SIZE} | Dataset: {Cfg.DATASET_YAML}")
    log.info(f"Output directory: {output_dir}")
    log.info(f"Phase 1: {Cfg.EPOCHS_PHASE1} epochs (freeze backbone)")
    log.info(f"Phase 2: {Cfg.EPOCHS_PHASE2} epochs (full fine-tune)")
    log_gpu_memory("Before training — ")

    # ===================== PHASE 1: Freeze Backbone =====================
    log.info("▶ Starting PHASE 1 (Backbone Frozen)")
    model = YOLO(Cfg.MODEL_SIZE) if not resume else YOLO(resume)
    
    model.train(
        data=Cfg.DATASET_YAML,
        epochs=Cfg.EPOCHS_PHASE1,
        imgsz=Cfg.IMAGE_SIZE,
        batch=Cfg.BATCH_SIZE,
        lr0=Cfg.LR_HEAD,
        weight_decay=Cfg.WEIGHT_DECAY,
        freeze=Cfg.FREEZE_LAYERS,           # Key: freeze backbone
        patience=Cfg.PATIENCE,
        amp=Cfg.USE_AMP,
        project=str(output_dir),
        name="phase1_freeze",
        exist_ok=True,
        verbose=False,
        **Cfg.AUG_CONFIG,
    )

    best_phase1 = _resolve_phase1_best_path(model, output_dir)
    log.info(f"Phase 1 checkpoint: {best_phase1}")
    
    # ===================== PHASE 2: Full Fine-Tune =====================
    log.info("▶ Starting PHASE 2 (Full Fine-Tune - Lower LR)")
    model = YOLO(str(best_phase1))
    
    model.train(
        data=Cfg.DATASET_YAML,
        epochs=Cfg.EPOCHS_PHASE2,
        imgsz=Cfg.IMAGE_SIZE,
        batch=Cfg.BATCH_SIZE,
        lr0=Cfg.LR_FULL,                    # Lower LR
        weight_decay=Cfg.WEIGHT_DECAY,
        freeze=0,                           # Unfreeze everything
        patience=Cfg.PATIENCE,
        amp=Cfg.USE_AMP,
        project=str(output_dir),
        name="phase2_full",
        exist_ok=True,
        **Cfg.AUG_CONFIG,
    )
    
    log.info("Training completed!")
    log.info(f"Final best model: {output_dir / 'phase2_full' / 'weights' / 'best.pt'}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()
    
    main(resume=args.resume)
