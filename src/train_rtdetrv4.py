#!/usr/bin/env python3
"""
RT-DETRv4 Two-Phase Training Script for Head Detection
=======================================================
Phase 1 (Freeze backbone):  Train head/encoder/decoder with backbone frozen.
Phase 2 (Full fine-tune):   Unfreeze backbone, resume from Phase 1 best,
                            train entire model with differential LR.

Strategy mirrors the existing YOLO (src/train_yolo.py) and
RF-DETR (rf-detr/train_rfdetr.py) two-phase workflows.

Usage:
    # Full two-phase training
    python src/train_rtdetrv4.py

    # Skip Phase 1, fine-tune from COCO checkpoint directly
    python src/train_rtdetrv4.py --tuning pretrain/rtv4_hgnetv2_s_coco.pth --skip-phase1

    # Resume Phase 2 from a checkpoint
    python src/train_rtdetrv4.py --resume outputs/rtv4_hgnetv2_s_head/phase2_full/checkpoint_0050.pth --skip-phase1

    # Evaluate only
    python src/train_rtdetrv4.py --test-only --resume outputs/rtv4_hgnetv2_s_head/phase2_full/best.pth
"""

import os
import sys
import glob
import subprocess
import logging
import torch
import yaml
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("RT-DETRv4-Train")

# Paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
RTDETRV4_ROOT = PROJECT_ROOT / "RT-DETRv4"
TRAIN_SCRIPT = RTDETRV4_ROOT / "train.py"

# CONFIG LOADING
def _load_config() -> dict:
    """
    Load training configuration from YAML.

    Returns:
        dict: Configuration dict.
    """
    default_path = PROJECT_ROOT / "configs" / "rtdetrv4.yaml"
    config_path = Path(
        os.environ.get("FACEBLUR_RTDETRV4_CONFIG", default_path)
    ).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"RT-DETRv4 config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise TypeError(f"Config must be a YAML mapping: {config_path}")

    return data

def log_gpu_memory(prefix: str = ""):
    """
    Logs the current GPU memory allocation, reservation and total capacity

    Args:
      prefix: Prefix to prepend to the log message.
    """
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1024**3
        reserv = torch.cuda.memory_reserved(i) / 1024**3
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        log.info(
            f"{prefix}GPU[{i}] {torch.cuda.get_device_name(i)}: "
            f"alloc={alloc:.1f}GB reserved={reserv:.1f}GB total={total:.1f}GB"
        )


# Path resolution
def _resolve_model_config(cfg: dict) -> Path:
    """
    Resolve the absolute path to the model's YAML configuration file.

    Args:
      cfg: The configuration dictionary containing the MODEL_CONFIG key.

    Returns:
      Path: The absolute path to the model's YAML configuration file.
    """
    config_name = cfg.get("MODEL_CONFIG", "rtv4_hgnetv2_s_head")
    config_path = RTDETRV4_ROOT / "configs" / "rtv4" / f"{config_name}.yml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Model config not found: {config_path}\n"
            f"Available: {list((RTDETRV4_ROOT / 'configs' / 'rtv4').glob('*.yml'))}"
        )
    return config_path


def _resolve_abs_path(relative_path: str) -> str:
    """
    Resolve the absolute path to a dataset directory relative to PROJECT_ROOT.

    Args:
      relative_path: The relative path to the dataset directory.

    Returns:
      str: The absolute path to the dataset directory.
    """
    p = Path(relative_path)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    return str(p)


def _find_best_checkpoint(output_dir: Path) -> Path:
    """
    Find the best checkpoint in an output directory.
    RT-DETRv4 saves checkpoints as checkpoint_best.pth or checkpoint_NNNN.pth.

    Args:
      output_dir: The output directory containing the checkpoints.

    Returns:
      Path: The absolute path to the best checkpoint.
    """
    # Priority order: best checkpoint first
    candidates = [
        output_dir / "checkpoint_best.pth",
        output_dir / "best.pth",
    ]

    for c in candidates:
        if c.exists():
            return c

    # Fallback: find the latest numbered checkpoint
    pattern = str(output_dir / "checkpoint_*.pth")
    ckpts = sorted(glob.glob(pattern))
    if ckpts:
        return Path(ckpts[-1])

    raise FileNotFoundError(
        f"No checkpoint found in {output_dir}. "
        f"Checked: {[str(c) for c in candidates]} and pattern {pattern}"
    )

# Command builder
def _build_base_cmd(cfg: dict, model_config: Path) -> list:
    """
    Build the base torchrun command for distributed training.

    Uses the current Python environment's torchrun (preferred) or falls back
    to python -m torch.distributed.run. Avoids any hardcoded venv paths.

    Args:
        cfg: The configuration dictionary containing training parameters.
        model_config: The absolute path to the model's YAML configuration file.

    Returns:
        list: The base command as a list of strings.
    """
    import shutil

    num_gpus = cfg.get("NUM_GPUS", 1)
    master_port = cfg.get("MASTER_PORT", 7777)

    # Prefer torchrun from current environment
    torchrun_bin = shutil.which("torchrun")

    if torchrun_bin:
        cmd = [
            torchrun_bin,
            f"--master_port={master_port}",
            f"--nproc_per_node={num_gpus}",
            str(TRAIN_SCRIPT),
        ]
    else:
        # Fallback to python module
        python_bin = sys.executable
        cmd = [
            python_bin,
            "-m", "torch.distributed.run",
            f"--master_port={master_port}",
            f"--nproc_per_node={num_gpus}",
            str(TRAIN_SCRIPT),
        ]

    cmd.extend(["-c", str(model_config)])

    if cfg.get("USE_AMP", True):
        cmd.append("--use-amp")

    seed = cfg.get("SEED")
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    return cmd

def _build_update_args(
    cfg: dict,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    lr_backbone: float,
    freeze_backbone: bool,
) -> list:
    """
    Build -u (update) arguments to override YAML config on the fly.

    Args:
      cfg: The configuration dictionary.
      output_dir: Path to the output directory.
      epochs: Number of epochs to train.
      batch_size: Batch size to use for training.
      lr: Learning rate to use for training.
      lr_backbone: Learning rate to use for backbone training.
      freeze_backbone: Whether to freeze the backbone during training.

    Returns:
      list: The list of update arguments.
    """
    updates = [
        f"output_dir={output_dir}",
        f"epoches={epochs}",
        f"train_dataloader.total_batch_size={batch_size}",
        f"val_dataloader.total_batch_size={batch_size}",
        f"flat_epoch={int(epochs * 0.6)}",
        f"no_aug_epoch={max(1, int(epochs * 0.1))}",
    ]

    # Dataset paths (resolve to absolute)
    for key, yaml_key in [
        ("TRAIN_IMG_FOLDER", "train_dataloader.dataset.img_folder"),
        ("TRAIN_ANN_FILE", "train_dataloader.dataset.ann_file"),
        ("VAL_IMG_FOLDER", "val_dataloader.dataset.img_folder"),
        ("VAL_ANN_FILE", "val_dataloader.dataset.ann_file"),
    ]:
        val = cfg.get(key)
        if val:
            updates.append(f"{yaml_key}={_resolve_abs_path(val)}")

    # Optimizer LR overrides
    updates.append(f"optimizer.lr={lr}")

    # Backbone freeze control
    # NOTE: When freeze_at >= 0, HGNetv2 sets requires_grad=False on frozen params.
    # The optimizer's get_optim_params() auto-excludes params with requires_grad=False,
    # so we don't need to manually set backbone LR to 0 — it's just not in the optimizer.
    if freeze_backbone:
        # freeze_at=4 freezes all 4 backbone stages + stem
        # freeze_stem_only=False ensures stages (not just stem) are frozen
        # freeze_norm=True converts BN to FrozenBatchNorm2d
        updates.append("HGNetv2.freeze_at=4")
        updates.append("HGNetv2.freeze_stem_only=False")
        updates.append("HGNetv2.freeze_norm=True")
    else:
        # Unfreeze backbone — LR is controlled by optimizer.params[0].lr in YAML config
        updates.append("HGNetv2.freeze_at=-1")
        updates.append("HGNetv2.freeze_norm=False")

    return updates


def _run_training(
    cmd: list,
    update_args: list,
    *,
    tuning: Optional[str] = None,
    resume: Optional[str] = None,
    test_only: bool = False,
) -> int:
    """
    Execute the training command and handle process lifecycle.

    Args:
      cmd: The base command (already contains torchrun and script path).
      update_args: List of -u override arguments.
      tuning: Optional tuning mode.
      resume: Optional resume checkpoint path.
      test_only: Whether to run only the test phase.

    Returns:
      int: The return code of the training process.
    """
    full_cmd = list(cmd)

    if resume:
        full_cmd.extend(["-r", str(resume)])
        log.info(f"Resuming from: {resume}")
    if tuning:
        full_cmd.extend(["-t", str(tuning)])
        log.info(f"Fine-tuning from: {tuning}")
    if test_only:
        full_cmd.append("--test-only")

    full_cmd.extend(["-u"] + update_args)

    # Environment
    env = os.environ.copy()
    if "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = "0"

    import signal

    log.info(f"Command: {' '.join(full_cmd)}")
    log.info("─" * 60)

    try:
        # Create a new process group (session) so we can kill the whole tree at once.
        # os.setsid is used in preexec_fn to ensure the child becomes a process group leader.
        process = subprocess.Popen(
            full_cmd, 
            cwd=str(RTDETRV4_ROOT), 
            env=env, 
            preexec_fn=os.setsid
        )
        process.wait()
        return process.returncode
    except KeyboardInterrupt:
        log.warning("Caught KeyboardInterrupt! Force killing process group...")
        try:
            # Kill the entire process group aggressively
            pgid = os.getpgid(process.pid)
            os.killpg(pgid, signal.SIGKILL)
            process.wait(timeout=5)
        except Exception:
            pass
        
        # Fallback: Explicitly kill any remaining RT-DETRv4 train processes
        # This acts as a safety net if process groups fail for some reason.
        try:
            subprocess.run(["pkill", "-9", "-f", "RT-DETRv4/train.py"], capture_output=True)
        except Exception:
            pass
            
        log.info("Cleanup complete. Exiting.")
        sys.exit(130)


# MAIN — Two-Phase Training
def main(
    resume: Optional[str] = None,
    tuning: Optional[str] = None,
    test_only: bool = False,
    skip_phase1: bool = False,
):
    cfg = _load_config()
    model_config = _resolve_model_config(cfg)

    phase1_output = PROJECT_ROOT / cfg.get("OUTPUT_DIR", "outputs/rtv4_hgnetv2_s_head") / "phase1_freeze"
    phase2_output = PROJECT_ROOT / cfg.get("OUTPUT_DIR", "outputs/rtv4_hgnetv2_s_head") / "phase2_full"
    phase1_output.mkdir(parents=True, exist_ok=True)
    phase2_output.mkdir(parents=True, exist_ok=True)

    # Phase settings
    p1_epochs = cfg.get("PHASE1_EPOCHS", 30)
    p1_lr = cfg.get("PHASE1_LR", 0.0004)
    p1_lr_bb = cfg.get("PHASE1_LR_BACKBONE", 0.0)
    p1_bs = cfg.get("PHASE1_BATCH_SIZE", 8)

    p2_epochs = cfg.get("PHASE2_EPOCHS", 120)
    p2_lr = cfg.get("PHASE2_LR", 0.0002)
    p2_lr_bb = cfg.get("PHASE2_LR_BACKBONE", 0.00002)
    p2_bs = cfg.get("PHASE2_BATCH_SIZE", 8)

    num_gpus = cfg.get("NUM_GPUS", 1)

    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║   RT-DETRv4 Two-Phase Training for Head Detection   ║")
    log.info("╚══════════════════════════════════════════════════════╝")
    log.info(f"  Model config : {model_config.name}")
    log.info(f"  Num GPUs     : {num_gpus}")
    log.info(f"  AMP          : {cfg.get('USE_AMP', True)}")
    log.info("")
    log.info(f"  ▶ Phase 1 (Freeze backbone):")
    log.info(f"    Epochs     : {p1_epochs}")
    log.info(f"    LR (head)  : {p1_lr}")
    log.info(f"    LR (bb)    : {p1_lr_bb}")
    log.info(f"    Batch size : {p1_bs}")
    log.info(f"    Output     : {phase1_output}")
    log.info("")
    log.info(f"  ▶ Phase 2 (Full fine-tune):")
    log.info(f"    Epochs     : {p2_epochs}")
    log.info(f"    LR (head)  : {p2_lr}")
    log.info(f"    LR (bb)    : {p2_lr_bb}")
    log.info(f"    Batch size : {p2_bs}")
    log.info(f"    Output     : {phase2_output}")
    log.info("═" * 56)

    log_gpu_memory("Before training — ")

    # Build base command
    base_cmd = _build_base_cmd(cfg, model_config)

    # ════════════════════════════════════════════
    # PHASE 1: Freeze Backbone
    # ════════════════════════════════════════════
    if not skip_phase1 and not test_only:
        log.info("")
        log.info("━" * 56)
        log.info("  ▶ PHASE 1: Backbone FROZEN — Training head/decoder")
        log.info("━" * 56)

        p1_updates = _build_update_args(
            cfg,
            output_dir=str(phase1_output),
            epochs=p1_epochs,
            batch_size=p1_bs,
            lr=p1_lr,
            lr_backbone=p1_lr_bb,
            freeze_backbone=True,
        )

        # Resolve tuning checkpoint to absolute path
        tuning_path = tuning or cfg.get("TUNING_CHECKPOINT")
        if tuning_path:
            tuning_path = _resolve_abs_path(tuning_path)

        rc = _run_training(
            base_cmd,
            p1_updates,
            tuning=tuning_path,
        )

        if rc != 0:
            log.error(f"Phase 1 failed with return code {rc}")
            sys.exit(rc)

        log.info("Phase 1 complete!")
        log_gpu_memory("After Phase 1 — ")

    # ════════════════════════════════════════════
    # PHASE 2: Full Fine-Tune (or eval-only)
    # ════════════════════════════════════════════
    log.info("")
    log.info("━" * 56)
    if test_only:
        log.info("  ▶ EVALUATION ONLY")
    else:
        log.info("  ▶ PHASE 2: Backbone UNFROZEN — Full fine-tune")
    log.info("━" * 56)

    # Determine tuning source for Phase 2
    p2_tuning = None
    p2_resume = resume  # If user explicitly passed --resume

    if not test_only and not skip_phase1 and p2_resume is None:
        # Phase 2 should fine-tune from Phase 1's best checkpoint
        try:
            phase1_best = _find_best_checkpoint(phase1_output)
            p2_tuning = str(phase1_best)
            log.info(f"  Tuning from Phase 1 best: {phase1_best}")
        except FileNotFoundError as e:
            log.warning(f"  {e}")
            log.warning("  Phase 2 will start from scratch (pretrained backbone only)")

    if skip_phase1 and p2_resume is None:
        # If skipping Phase 1 and no resume, use tuning checkpoint
        p2_tuning = tuning or cfg.get("TUNING_CHECKPOINT")
        if p2_tuning:
            p2_tuning = _resolve_abs_path(p2_tuning)

    if test_only and p2_resume is None:
        # For test-only, try to find best Phase 2 checkpoint
        try:
            p2_resume = str(_find_best_checkpoint(phase2_output))
            log.info(f"  Evaluating: {p2_resume}")
        except FileNotFoundError:
            try:
                p2_resume = str(_find_best_checkpoint(phase1_output))
                log.info(f"  Evaluating Phase 1 best: {p2_resume}")
            except FileNotFoundError:
                log.error("No checkpoint found for evaluation!")
                sys.exit(1)

    p2_updates = _build_update_args(
        cfg,
        output_dir=str(phase2_output),
        epochs=p2_epochs,
        batch_size=p2_bs,
        lr=p2_lr,
        lr_backbone=p2_lr_bb,
        freeze_backbone=False,
    )

    # Resolve tuning and resume paths to absolute to prevent CWD issues
    if p2_tuning:
        p2_tuning = _resolve_abs_path(p2_tuning)
    if p2_resume:
        p2_resume = _resolve_abs_path(p2_resume)

    rc = _run_training(
        base_cmd,
        p2_updates,
        tuning=p2_tuning,
        resume=p2_resume,
      test_only=test_only,
    )

    if rc != 0:
        log.error(f"Phase 2 failed with return code {rc}")
        sys.exit(rc)

    if test_only:
        log.info("Evaluation complete!")
    else:
        log.info("")
        log.info("Two-phase training complete!")
        log.info(f"  Phase 1 checkpoints: {phase1_output}")
        log.info(f"  Phase 2 checkpoints: {phase2_output}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="RT-DETRv4 Two-Phase Training for Head Detection"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training from (skips to Phase 2)",
    )
    parser.add_argument(
        "--tuning", type=str, default=None,
        help="Path to pretrained checkpoint to fine-tune from "
             "(e.g. COCO-pretrained RT-DETRv4)",
    )
    parser.add_argument(
        "--test-only", action="store_true", default=False,
        help="Run evaluation only (uses best checkpoint)",
    )
    parser.add_argument(
        "--skip-phase1", action="store_true", default=False,
        help="Skip Phase 1 (freeze) and go directly to Phase 2 (full fine-tune)",
    )
    args = parser.parse_args()

    main(
        resume=args.resume,
        tuning=args.tuning,
        test_only=args.test_only,
        skip_phase1=args.skip_phase1,
    )
