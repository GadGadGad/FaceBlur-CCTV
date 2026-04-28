"""
RF-DETR Two-Phase Fine-Tuning Script
=====================================
Chiến lược:
  Phase 1 (Epoch 0 → FREEZE_EPOCHS-1): Freeze backbone/encoder, chỉ train detection head.
  Phase 2 (Epoch FREEZE_EPOCHS+):      Unfreeze toàn bộ, fine-tune với differential LR.

Optimizer : AdamW
Scheduler : Linear Warmup → Cosine Annealing
"""

import math
import logging
from pathlib import Path
from typing import Any, Optional

import torch
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer
from config import AppConfig as Cfg
# ──────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("TwoPhase")


def _resolve_output_dir(output_dir: str) -> Path:
    """Resolve output dir consistently with YOLO (absolute and deterministic)."""
    base_dir = Path(__file__).resolve().parents[1]  # faceblur/
    path = Path(output_dir).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


# ──────────────────────────────────────────────
# GPU MEMORY CHECK
# ──────────────────────────────────────────────

def log_gpu_memory(prefix: str = "") -> None:
    """In GPU memory usage hiện tại ra log."""
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        alloc  = torch.cuda.memory_allocated(i) / 1024**3
        reserv = torch.cuda.memory_reserved(i)  / 1024**3
        total  = torch.cuda.get_device_properties(i).total_memory / 1024**3
        log.info(f"  {prefix}GPU[{i}] {torch.cuda.get_device_name(i)}: "
                 f"alloc={alloc:.1f}GB  reserved={reserv:.1f}GB  total={total:.1f}GB")


def check_gpu_memory_sufficient(peak_batch_size: int) -> None:
    """
    Cảnh báo sớm nếu GPU có thể không đủ memory cho config hiện tại.
    Estimate thô: RF-DETR Base ~330M params × ~6 bytes (fp16 + grad + optimizer) + EMA ~2GB.
    """
    if not torch.cuda.is_available():
        log.warning("⚠️  Không tìm thấy GPU. Training sẽ rất chậm trên CPU.")
        return

    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    log.info(f"  GPU detected: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB)")

    # Ước tính thô memory cần thiết
    # RF-DETR Base ~ 335M params, fp16 forward = ~2GB, gradient = ~2GB, Adam = ~4GB, EMA = ~2GB
    # Tổng ~ 10-12 GB tối thiểu
    resolution_factor = (Cfg.RESOLUTION / 640) ** 2
    estimated_gb = 10.0 * resolution_factor * (peak_batch_size / 4)
    if Cfg.USE_EMA:
        estimated_gb += 2.0

    if estimated_gb > total_gb * 0.9:
        log.warning("━" * 60)
        log.warning(f"  ⚠️  OOM RISK: Cần ~{estimated_gb:.1f}GB nhưng GPU chỉ có {total_gb:.1f}GB")
        log.warning(f"  Gợi ý: Giảm RESOLUTION ({Cfg.RESOLUTION} → 560/640)")
        log.warning(f"         Giảm peak batch size ({peak_batch_size} → {max(1, peak_batch_size//2)})")
        log.warning(f"         Tăng GRAD_ACCUM_STEPS để bù effective batch")
        log.warning("━" * 60)
    else:
        log.info(f"  Estimated memory: ~{estimated_gb:.1f}GB / {total_gb:.1f}GB — OK")


# ══════════════════════════════════════════════
# 1. UTILITY — Khám phá cấu trúc model
# ══════════════════════════════════════════════

def print_model_groups(module: RFDETRModelModule):
    """In ra các nhóm tham số và số lượng tham số của từng nhóm."""
    backbone_params, head_params, other_params = 0, 0, 0
    for name, param in module.model.named_parameters():
        n = param.numel()
        if _is_backbone_param(name):
            backbone_params += n
        elif _is_head_param(name):
            head_params += n
        else:
            other_params += n
    total = backbone_params + head_params + other_params
    log.info("=" * 55)
    log.info(f"  Model parameter breakdown:")
    log.info(f"  Backbone  : {backbone_params:>10,}  ({100*backbone_params/total:.1f}%)")
    log.info(f"  Head      : {head_params:>10,}  ({100*head_params/total:.1f}%)")
    log.info(f"  Other     : {other_params:>10,}  ({100*other_params/total:.1f}%)")
    log.info(f"  Total     : {total:>10,}")
    log.info("=" * 55)


def _is_backbone_param(name: str) -> bool:
    """Identify backbone (DINOv2 ViT) parameters by name.

    RF-DETR parameter naming convention:
      - backbone.0.*  → DINOv2 ViT backbone  ← muốn freeze/unfreeze
      - transformer.encoder.* → pixel decoder encoder  ← KHÔNG phải backbone
      - transformer.decoder.* → detection head decoder

    WARNING: Không dùng "encoder" vì nó match nhầm transformer.encoder.*
    """
    name_lower = name.lower()
    # Chỉ dùng "backbone" — đủ để cover tất cả backbone.0.* params
    return name_lower.startswith("backbone")


def _is_head_param(name: str) -> bool:
    """Identify detection head parameters by name."""
    head_keywords = ["class_embed", "bbox_embed", "query_embed",
                     "dec_layers", "decoder", "head"]
    return any(kw in name.lower() for kw in head_keywords)


def _coerce_float(value: Any, field_name: str, ann_id: Any) -> float:
    """Coerce numeric-like values to float with explicit error context."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError as exc:
            raise TypeError(
                f"Invalid {field_name} value '{value}' in annotation id={ann_id}."
            ) from exc
    raise TypeError(
        f"Invalid {field_name} type {type(value).__name__} in annotation id={ann_id}."
    )


def _coerce_int(value: Any, field_name: str, ann_id: Any) -> int:
    """Coerce integer-like values to int with explicit error context."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise TypeError(
            f"Invalid non-integer {field_name} value '{value}' in annotation id={ann_id}."
        )
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = float(text)
        except ValueError as exc:
            raise TypeError(
                f"Invalid {field_name} value '{value}' in annotation id={ann_id}."
            ) from exc
        if not parsed.is_integer():
            raise TypeError(
                f"Invalid non-integer {field_name} value '{value}' in annotation id={ann_id}."
            )
        return int(parsed)
    raise TypeError(
        f"Invalid {field_name} type {type(value).__name__} in annotation id={ann_id}."
    )


def _read_resume_checkpoint_metadata(ckpt_path: str) -> dict[str, Optional[int]]:
    """Read lightweight checkpoint metadata used to safely resume optimizer state.

    Returns a dict with:
      - epoch: checkpoint epoch if available
      - optimizer_group_count: number of optimizer param groups in checkpoint
    """
    metadata: dict[str, Optional[int]] = {
        "epoch": None,
        "optimizer_group_count": None,
    }

    try:
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(ckpt_path, map_location="cpu")
    except FileNotFoundError:
        log.warning(f"Resume checkpoint not found: {ckpt_path}")
        return metadata
    except Exception as exc:
        log.warning(f"Could not read resume checkpoint metadata from {ckpt_path}: {exc}")
        return metadata

    epoch_val = checkpoint.get("epoch")
    if isinstance(epoch_val, (int, float)):
        metadata["epoch"] = int(epoch_val)

    optimizer_states = checkpoint.get("optimizer_states")
    if isinstance(optimizer_states, list) and len(optimizer_states) > 0:
        first_optimizer = optimizer_states[0]
        if isinstance(first_optimizer, dict):
            param_groups = first_optimizer.get("param_groups")
            if isinstance(param_groups, list):
                metadata["optimizer_group_count"] = len(param_groups)

    return metadata


def enable_coco_numeric_string_patch():
    """
    Monkey-patch ConvertCoco để chấp nhận annotation có numeric string,
    ví dụ bbox chứa "108.50" thay vì 108.5.
    """
    from rfdetr.datasets.coco import ConvertCoco

    if getattr(ConvertCoco, "_two_phase_numeric_patch", False):
        return

    original_call = ConvertCoco.__call__

    def patched_call(self, image, target):
        annotations = target.get("annotations", [])
        if not annotations:
            return original_call(self, image, target)

        needs_fix = False
        fixed_annotations = []

        for obj in annotations:
            bbox = obj.get("bbox")
            area = obj.get("area")
            category_id = obj.get("category_id")
            iscrowd = obj.get("iscrowd", 0)

            has_numeric_string = (
                isinstance(area, str)
                or isinstance(category_id, str)
                or isinstance(iscrowd, str)
                or (isinstance(bbox, (list, tuple)) and any(isinstance(v, str) for v in bbox))
            )

            if not has_numeric_string:
                fixed_annotations.append(obj)
                continue

            needs_fix = True
            ann_id = obj.get("id", "unknown")
            fixed_obj = dict(obj)

            if isinstance(bbox, (list, tuple)):
                fixed_obj["bbox"] = [_coerce_float(v, "bbox", ann_id) for v in bbox]

            if "area" in fixed_obj:
                fixed_obj["area"] = _coerce_float(fixed_obj["area"], "area", ann_id)

            if "category_id" in fixed_obj:
                fixed_obj["category_id"] = _coerce_int(fixed_obj["category_id"], "category_id", ann_id)

            if "iscrowd" in fixed_obj:
                fixed_obj["iscrowd"] = _coerce_int(fixed_obj["iscrowd"], "iscrowd", ann_id)

            fixed_annotations.append(fixed_obj)

        if needs_fix:
            patched_target = dict(target)
            patched_target["annotations"] = fixed_annotations
            return original_call(self, image, patched_target)

        return original_call(self, image, target)

    ConvertCoco.__call__ = patched_call
    setattr(ConvertCoco, "_two_phase_numeric_patch", True)
    log.info("Enabled COCO numeric-string coercion patch (bbox/area/category_id/iscrowd).")


# ══════════════════════════════════════════════
# 2. CALLBACK — GPU Memory Monitor
# ══════════════════════════════════════════════

class GPUMemoryCallback(pl.Callback):
    """Log GPU memory usage mỗi N epoch để theo dõi memory leak."""

    def __init__(self, every_n_epochs: int = 5):
        self.every_n_epochs = every_n_epochs

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if trainer.current_epoch % self.every_n_epochs == 0:
            log_gpu_memory(prefix=f"Epoch {trainer.current_epoch} ")


# ══════════════════════════════════════════════
# 3. CALLBACK — Freeze / Unfreeze backbone
# ══════════════════════════════════════════════

class TwoPhaseCallback(pl.Callback):
    """
    Phase 1 (epoch < freeze_epochs) : Freeze backbone → chỉ train head.
    Phase 2 (epoch >= freeze_epochs): Unfreeze toàn bộ → full fine-tune.
    """

    def __init__(
        self,
        freeze_epochs: int = Cfg.FREEZE_EPOCHS,
        batch_size_phase1: int = Cfg.BATCH_SIZE_FREEZE,
        batch_size_phase2: int = Cfg.BATCH_SIZE_UNFREEZE,
    ):
        self.freeze_epochs = freeze_epochs
        self.batch_size_phase1 = batch_size_phase1
        self.batch_size_phase2 = batch_size_phase2
        self._phase = None
        self._batch_phase = None

    # ── helpers ───────────────────────────────
    def _phase_for_epoch(self, epoch: int) -> int:
        return 1 if epoch < self.freeze_epochs else 2

    def _batch_size_for_phase(self, phase: int) -> int:
        return self.batch_size_phase1 if phase == 1 else self.batch_size_phase2

    def _set_phase_batch_size(self, trainer: pl.Trainer, phase: int, *, epoch_hint: int) -> None:
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            return

        train_config = getattr(datamodule, "train_config", None)
        if train_config is None or not hasattr(train_config, "batch_size"):
            return

        target_bs = self._batch_size_for_phase(phase)
        current_bs = getattr(train_config, "batch_size", None)
        if current_bs == target_bs and self._batch_phase == phase:
            return

        train_config.batch_size = target_bs
        self._batch_phase = phase

        phase_name = "PHASE 1 (freeze)" if phase == 1 else "PHASE 2 (unfreeze)"
        log.info(f"  Batch size set to {target_bs} for {phase_name} at epoch {epoch_hint}")

    def _set_backbone_grad(self, module: RFDETRModelModule, requires_grad: bool):
        frozen_count = trainable_count = 0
        for name, param in module.model.named_parameters():
            if _is_backbone_param(name):
                param.requires_grad_(requires_grad)
                if requires_grad:
                    trainable_count += param.numel()
                else:
                    frozen_count += param.numel()
        return frozen_count, trainable_count

    def _log_trainable(self, module: RFDETRModelModule):
        trainable = sum(p.numel() for p in module.model.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in module.model.parameters())
        log.info(f"  Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    # ── lifecycle ─────────────────────────────
    def on_fit_start(self, trainer: pl.Trainer, pl_module: RFDETRModelModule):
        current_phase = self._phase_for_epoch(trainer.current_epoch)
        self._set_phase_batch_size(trainer, current_phase, epoch_hint=trainer.current_epoch)

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: RFDETRModelModule):
        epoch = trainer.current_epoch
        new_phase = self._phase_for_epoch(epoch)

        # Đảm bảo train_config.batch_size luôn khớp phase hiện tại.
        self._set_phase_batch_size(trainer, new_phase, epoch_hint=epoch)

        if new_phase == self._phase:
            return   # Không thay đổi gì

        self._phase = new_phase

        if new_phase == 1:
            # ── Phase 1: Freeze backbone ─────
            frozen, _ = self._set_backbone_grad(pl_module, requires_grad=False)
            log.info("━" * 55)
            log.info(f"  ▶ PHASE 1 | Epoch {epoch:>3}  — Backbone FROZEN")
            log.info(f"    Frozen params: {frozen:,}")
            self._log_trainable(pl_module)
            log.info("━" * 55)

        else:
            # ── Phase 2: Unfreeze backbone ───
            _, trainable = self._set_backbone_grad(pl_module, requires_grad=True)
            log.info("━" * 55)
            log.info(f"  ▶ PHASE 2 | Epoch {epoch:>3}  — Backbone UNFROZEN (full fine-tune)")
            log.info(f"    Newly trainable params: {trainable:,}")
            self._log_trainable(pl_module)
            log.info("━" * 55)

            # Cập nhật optimizer để backbone params có LR_BACKBONE
            self._update_optimizer_lr(trainer, pl_module)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: RFDETRModelModule):
        # Nếu cấu hình batch khác nhau theo phase, chuẩn bị batch size cho epoch kế tiếp.
        # Khi trainer reload dataloaders mỗi epoch, giá trị này sẽ có hiệu lực ngay epoch sau.
        next_epoch = trainer.current_epoch + 1
        next_phase = self._phase_for_epoch(next_epoch)
        self._set_phase_batch_size(trainer, next_phase, epoch_hint=next_epoch)

    def _update_optimizer_lr(self, trainer: pl.Trainer, pl_module: RFDETRModelModule):
        """
        Sau khi unfreeze backbone, thêm backbone params vào optimizer
        với learning rate thấp hơn (LR_BACKBONE).

        FIX: Sau khi add_param_group, phải sync cả scheduler.base_lrs và
        scheduler.lr_lambdas (đối với LambdaLR). Nếu chỉ sync base_lrs,
        PyTorch mới (zip(..., strict=True)) sẽ raise ValueError do lệch length.
        """
        optimizer = trainer.optimizers[0]

        # Tập hợp params đã có trong optimizer
        existing_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}

        # Thêm backbone params mới được unfreeze
        new_backbone_params = [
            p for n, p in pl_module.model.named_parameters()
            if _is_backbone_param(n) and p.requires_grad and id(p) not in existing_ids
        ]

        if new_backbone_params:
            optimizer.add_param_group({
                "params": new_backbone_params,
                "lr": Cfg.LR_BACKBONE,
                "weight_decay": Cfg.WEIGHT_DECAY,
                "name": "backbone_phase2",
            })
            log.info(f"  Added {len(new_backbone_params)} backbone param tensors "
                     f"to optimizer with lr={Cfg.LR_BACKBONE:.0e}")

            # FIX: PyTorch LambdaLR chỉ track param_groups tồn tại khi nó được
            # khởi tạo. Phải sync lại cả base_lrs và lr_lambdas để scheduler
            # step() cover group mới mà không văng lỗi strict zip length.
            #
            # NOTE: API lấy scheduler khác nhau giữa các version Lightning:
            # - trainer.lr_schedulers
            # - trainer.lr_scheduler_configs
            # - pl_module.lr_schedulers()
            # Nên dùng fallback an toàn để tránh AttributeError.
            scheduler_candidates = []

            trainer_scheds = getattr(trainer, "lr_schedulers", None)
            if trainer_scheds:
                scheduler_candidates.extend(trainer_scheds if isinstance(trainer_scheds, list) else [trainer_scheds])

            trainer_sched_cfgs = getattr(trainer, "lr_scheduler_configs", None)
            if trainer_sched_cfgs:
                scheduler_candidates.extend(
                    trainer_sched_cfgs if isinstance(trainer_sched_cfgs, list) else [trainer_sched_cfgs]
                )

            if not scheduler_candidates:
                try:
                    module_scheds = pl_module.lr_schedulers()
                    scheduler_candidates.extend(module_scheds if isinstance(module_scheds, list) else [module_scheds])
                except Exception:
                    pass

            synced_any = False
            for sched_cfg in scheduler_candidates:
                # Lightning config object/dict có thể wrap scheduler trong field "scheduler"
                sched = getattr(sched_cfg, "scheduler", None)
                if sched is None and isinstance(sched_cfg, dict):
                    sched = sched_cfg.get("scheduler")
                if sched is None:
                    sched = sched_cfg

                target_groups = len(optimizer.param_groups)

                if hasattr(sched, "base_lrs"):
                    # Thêm base_lr cho group mới (LR_BACKBONE là giá trị gốc)
                    missing_base = target_groups - len(sched.base_lrs)
                    if missing_base > 0:
                        sched.base_lrs.extend([Cfg.LR_BACKBONE] * missing_base)
                        synced_any = True
                        log.info(
                            f"  Synced scheduler.base_lrs → added {missing_base} backbone base_lr entries"
                        )

                if hasattr(sched, "lr_lambdas"):
                    # LambdaLR lưu 1 callable / param_group. Cần sync để không mismatch với base_lrs.
                    missing_lambdas = target_groups - len(sched.lr_lambdas)
                    if missing_lambdas > 0:
                        lambda_template = sched.lr_lambdas[0] if sched.lr_lambdas else (lambda _: 1.0)
                        sched.lr_lambdas.extend([lambda_template] * missing_lambdas)
                        synced_any = True
                        log.info(
                            f"  Synced scheduler.lr_lambdas → added {missing_lambdas} lambda entries"
                        )

            if not synced_any:
                log.warning(
                    "  Could not sync scheduler internals automatically; backbone LR schedule may be incorrect."
                )


class Phase2EarlyStoppingCallback(pl.Callback):
    """Disable early stopping in phase 1 and reset counters at phase 2 boundary."""

    def __init__(self, freeze_epochs: int = Cfg.FREEZE_EPOCHS):
        self.freeze_epochs = freeze_epochs
        self._phase2_reset_done = False
        self._original_patience: dict[int, int] = {}

    def _is_phase1(self, epoch: int) -> bool:
        return epoch < self.freeze_epochs

    @staticmethod
    def _is_early_stopping_callback(cb: pl.Callback) -> bool:
        return cb.__class__.__name__ == "EarlyStopping"

    @staticmethod
    def _reset_early_stopping_state(cb: pl.Callback) -> None:
        if hasattr(cb, "wait_count"):
            cb.wait_count = 0
        if hasattr(cb, "stopped_epoch"):
            cb.stopped_epoch = 0
        if hasattr(cb, "best_score") and hasattr(cb, "mode"):
            if getattr(cb, "mode") == "min":
                cb.best_score = torch.tensor(float("inf"))
            else:
                cb.best_score = torch.tensor(float("-inf"))

    def _iter_early_stopping_callbacks(self, trainer: pl.Trainer):
        for cb in trainer.callbacks:
            if self._is_early_stopping_callback(cb):
                yield cb

    def _disable_in_phase1(self, trainer: pl.Trainer) -> None:
        for cb in self._iter_early_stopping_callbacks(trainer):
            cb_id = id(cb)
            if cb_id not in self._original_patience and hasattr(cb, "patience"):
                self._original_patience[cb_id] = cb.patience
                cb.patience = 10**9

    def _enable_and_reset_for_phase2(self, trainer: pl.Trainer) -> None:
        if self._phase2_reset_done:
            return

        reset_count = 0
        for cb in self._iter_early_stopping_callbacks(trainer):
            cb_id = id(cb)
            if cb_id in self._original_patience and hasattr(cb, "patience"):
                cb.patience = self._original_patience[cb_id]
            self._reset_early_stopping_state(cb)
            reset_count += 1

        if reset_count > 0:
            trainer.should_stop = False
            log.info(
                "  Reset early-stopping state at phase 2 start; patience now counts from phase 2."
            )

        self._phase2_reset_done = True

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if self._is_phase1(trainer.current_epoch):
            self._disable_in_phase1(trainer)

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        current_epoch = trainer.current_epoch
        if self._is_phase1(current_epoch):
            self._disable_in_phase1(trainer)
            trainer.should_stop = False
            return
        self._enable_and_reset_for_phase2(trainer)

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if self._is_phase1(trainer.current_epoch):
            trainer.should_stop = False


# ══════════════════════════════════════════════
# 3. CUSTOM MODEL MODULE — Override configure_optimizers
# ══════════════════════════════════════════════

class TwoPhaseModelModule(RFDETRModelModule):
    """
    Subclass RFDETRModelModule để custom optimizer và scheduler:
      - AdamW với differential LR (head vs backbone)
      - Linear Warmup → Cosine Annealing
    """

    def __init__(self, model_config, train_config,
                 freeze_epochs: int = Cfg.FREEZE_EPOCHS,
                 warmup_epochs: int = Cfg.WARMUP_EPOCHS,
                 include_backbone_group: bool = False):
        super().__init__(model_config, train_config)
        self.freeze_epochs = freeze_epochs
        self.warmup_epochs = warmup_epochs
        self.include_backbone_group = include_backbone_group

    def configure_optimizers(self):
        """
        Phase 1: chỉ head params trong optimizer (backbone chưa được thêm vào).
        Phase 2: TwoPhaseCallback sẽ add_param_group() backbone với LR_BACKBONE.

        Scheduler: Linear Warmup (epoch FREEZE_EPOCHS → FREEZE_EPOCHS+WARMUP_EPOCHS)
                   sau đó Cosine Annealing → 0.
        """
        # Tách params thành head và backbone
        head_params     = []
        backbone_params = []
        other_params    = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if _is_backbone_param(name):
                backbone_params.append(param)
            elif _is_head_param(name):
                head_params.append(param)
            else:
                other_params.append(param)

        # Đặt tên cho từng group để dễ debug
        param_groups = [
            {"params": head_params,  "lr": Cfg.LR_HEAD,     "weight_decay": Cfg.WEIGHT_DECAY, "name": "head"},
            {"params": other_params, "lr": Cfg.LR_HEAD,     "weight_decay": Cfg.WEIGHT_DECAY, "name": "decoder"},
            # Backbone sẽ được add bởi TwoPhaseCallback khi bắt đầu Phase 2
        ]

        # Khi resume từ checkpoint phase 2, optimizer state đã có backbone group.
        # Cần khởi tạo cùng cấu trúc param_groups trước khi Lightning restore state.
        if self.include_backbone_group and len(backbone_params) > 0:
            param_groups.append(
                {
                    "params": backbone_params,
                    "lr": Cfg.LR_BACKBONE,
                    "weight_decay": Cfg.WEIGHT_DECAY,
                    "name": "backbone_resume",
                }
            )

        # Lọc bỏ group rỗng
        param_groups = [g for g in param_groups if len(g["params"]) > 0]

        optimizer = AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

        # ── Scheduler: Warmup + Cosine ─────────────────────────────────────
        # - Epoch 0 → freeze_epochs-1   : LR giữ ở LR_HEAD (phase 1, head only)
        # - Epoch freeze_epochs → +warmup: Linear warmup
        # - Epoch freeze_epochs+warmup → total: Cosine decay → LR_HEAD * 0.01
        total_epochs    = self.trainer.max_epochs if hasattr(self, "trainer") else Cfg.TOTAL_EPOCHS
        warmup_start    = self.freeze_epochs
        warmup_end      = self.freeze_epochs + self.warmup_epochs
        min_lr_ratio    = 0.01    # Minimum lr = 1% of base lr

        def lr_lambda(current_epoch: int) -> float:
            if current_epoch < warmup_start:
                # Phase 1: constant LR (backbone frozen, không cần thay đổi)
                return 1.0
            elif current_epoch < warmup_end:
                # Linear warmup trong phase 2 đầu
                progress = (current_epoch - warmup_start) / max(self.warmup_epochs, 1)
                return min_lr_ratio + (1.0 - min_lr_ratio) * progress
            else:
                # Cosine decay
                cosine_epochs = total_epochs - warmup_end
                progress = (current_epoch - warmup_end) / max(cosine_epochs, 1)
                cosine_val = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_val

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
                "name": "warmup_cosine",
            },
        }


# ══════════════════════════════════════════════
# 4. HELPER — Build model config
# ══════════════════════════════════════════════

def _get_model_config(size: str, num_classes: int):
    """Trả về model config theo size string."""
    # Import module-level to avoid ImportError on optional configs
    # (e.g. some rfdetr versions do not provide RFDETRXLargeConfig).
    import rfdetr.config as cfg

    size_key = size.strip().lower()

    configs = {
        "base": getattr(cfg, "RFDETRBaseConfig", None),
        "nano": getattr(cfg, "RFDETRNanoConfig", None),
        "small": getattr(cfg, "RFDETRSmallConfig", None),
        "medium": getattr(cfg, "RFDETRMediumConfig", None),
        "large": getattr(cfg, "RFDETRLargeConfig", None),
        # Optional in some versions
        "xlarge": getattr(cfg, "RFDETRXLargeConfig", None),
    }

    # Keep only available configs in the current installed package.
    available_configs = {k: v for k, v in configs.items() if v is not None}

    if size_key not in available_configs:
        raise ValueError(
            f"Unknown or unsupported model size '{size}'. "
            f"Available sizes in your rfdetr version: {sorted(available_configs.keys())}"
        )

    return available_configs[size_key](num_classes=num_classes)


def _resolve_tuning_checkpoint(tuning: Optional[str]) -> Optional[str]:
    """Resolve optional tuning checkpoint path to an absolute local path."""
    if tuning is None:
        return None
    tuning_path = Path(tuning).expanduser()
    if not tuning_path.is_absolute():
        tuning_path = (Path.cwd() / tuning_path).resolve()
    if not tuning_path.exists():
        raise FileNotFoundError(f"Tuning checkpoint not found: {tuning_path}")
    return str(tuning_path)


# ══════════════════════════════════════════════
# 5. MAIN — Training entry point
# ══════════════════════════════════════════════

def main(
    resume: Optional[str] = None,
    tuning: Optional[str] = None,
    *,
    freeze_epochs_override: Optional[int] = None,
    max_epochs_override: Optional[int] = None,
    batch_size_freeze_override: Optional[int] = None,
    batch_size_unfreeze_override: Optional[int] = None,
    trainer_overrides: Optional[dict[str, Any]] = None,
):
    if resume is not None and tuning is not None:
        raise ValueError("Use either --resume or --tuning, not both.")

    resolved_tuning = _resolve_tuning_checkpoint(tuning or Cfg.TUNING_CHECKPOINT)

    active_freeze_epochs = max(0, freeze_epochs_override) if freeze_epochs_override is not None else Cfg.FREEZE_EPOCHS
    active_total_epochs = max(1, max_epochs_override) if max_epochs_override is not None else Cfg.TOTAL_EPOCHS
    active_batch_size_phase1 = (
        max(1, batch_size_freeze_override)
        if batch_size_freeze_override is not None
        else Cfg.BATCH_SIZE_FREEZE
    )
    active_batch_size_phase2 = (
        max(1, batch_size_unfreeze_override)
        if batch_size_unfreeze_override is not None
        else Cfg.BATCH_SIZE_UNFREEZE
    )
    resolved_output_dir = _resolve_output_dir(Cfg.OUTPUT_DIR)
    active_trainer_overrides = dict(trainer_overrides or {})

    resume_epoch = None
    include_backbone_group_on_init = False
    if resume is not None:
        resume_meta = _read_resume_checkpoint_metadata(resume)
        resume_epoch = resume_meta.get("epoch")
        resume_group_count = resume_meta.get("optimizer_group_count")

        if resume_group_count is not None:
            include_backbone_group_on_init = resume_group_count >= 3
        elif resume_epoch is not None:
            include_backbone_group_on_init = resume_epoch >= active_freeze_epochs

        if include_backbone_group_on_init:
            log.info(
                "  Resume checkpoint chứa optimizer phase 2; "
                "sẽ khởi tạo backbone param group trước khi restore."
            )

    # Nếu 2 phase dùng batch size khác nhau, cần reload dataloader mỗi epoch
    # để đổi batch size đúng tại mốc chuyển phase.
    if active_batch_size_phase1 != active_batch_size_phase2:
        active_trainer_overrides.setdefault("reload_dataloaders_every_n_epochs", 1)

    start_epoch = (resume_epoch + 1) if resume_epoch is not None else 0
    starts_in_phase2 = start_epoch >= active_freeze_epochs
    initial_batch_size = active_batch_size_phase2 if starts_in_phase2 else active_batch_size_phase1

    # Lightning sets max_epochs=1 internally when fast_dev_run is enabled,
    # which is incompatible with resuming from a checkpoint at epoch > 0.
    fast_dev_run_steps = active_trainer_overrides.pop("fast_dev_run", None)
    if fast_dev_run_steps is not None:
        if resume is not None:
            quick_batches = int(fast_dev_run_steps)
            quick_batches = max(1, quick_batches)
            active_trainer_overrides.setdefault("limit_train_batches", quick_batches)
            active_trainer_overrides.setdefault("limit_val_batches", quick_batches)
            log.warning(
                "fast_dev_run không tương thích với --resume (PTL ép max_epochs=1). "
                f"Đã chuyển sang limit_train_batches={quick_batches}, limit_val_batches={quick_batches}."
            )
        else:
            active_trainer_overrides["fast_dev_run"] = int(fast_dev_run_steps)

    log.info("╔══════════════════════════════════════════════════╗")
    log.info("║   RF-DETR Two-Phase Fine-Tuning                  ║")
    log.info("╚══════════════════════════════════════════════════╝")
    log.info(f"  Dataset   : {Cfg.DATASET_DIR}")
    log.info(f"  Model     : RF-DETR {Cfg.MODEL_SIZE.upper()}")
    log.info(f"  Classes   : {Cfg.NUM_CLASSES}")
    if resolved_tuning is not None:
        log.info(f"  Tuning    : {resolved_tuning}")
    elif resume is not None:
        log.info(f"  Resume    : {resume}")
    log.info(f"  Output dir: {resolved_output_dir}")
    log.info(
        f"  Phase 1   : Epoch 0 → {active_freeze_epochs - 1}  "
        f"(backbone frozen, batch={active_batch_size_phase1}, LR_HEAD={Cfg.LR_HEAD:.0e})"
    )
    log.info(
        f"  Phase 2   : Epoch {active_freeze_epochs}+          "
        f"(full model, batch={active_batch_size_phase2}, LR_HEAD={Cfg.LR_HEAD:.0e}, LR_BACKBONE={Cfg.LR_BACKBONE:.0e})"
    )
    log.info(f"  Warmup    : {Cfg.WARMUP_EPOCHS} epoch sau khi unfreeze")
    log.info(f"  Epochs    : {Cfg.TOTAL_EPOCHS}")
    log.info(f"  Resolution: {Cfg.RESOLUTION}")
    log.info(f"  Start at  : Epoch {start_epoch} (batch={initial_batch_size})")
    if active_trainer_overrides:
        log.info(f"  Trainer overrides: {active_trainer_overrides}")
    log.info("")

    # Kiểm tra GPU memory trước khi bắt đầu — cảnh báo sớm nếu OOM risk.
    peak_batch_size = max(active_batch_size_phase1, active_batch_size_phase2)
    check_gpu_memory_sufficient(peak_batch_size=peak_batch_size)
    log_gpu_memory(prefix="Before training — ")

    # Patch parser để xử lý dataset có numeric string trong COCO annotation.
    enable_coco_numeric_string_patch()

    # ── Build configs ──────────────────────────────────────────────────────
    model_config = _get_model_config(Cfg.MODEL_SIZE, Cfg.NUM_CLASSES)
    if resolved_tuning is not None:
        # Use weights-only initialization and let RF-DETR handle class-count adaptation.
        model_config.pretrain_weights = resolved_tuning

    train_config = TrainConfig(
        dataset_dir       = Cfg.DATASET_DIR,
        output_dir        = str(resolved_output_dir),
        epochs            = active_total_epochs,
        batch_size        = initial_batch_size,
        grad_accum_steps  = Cfg.GRAD_ACCUM_STEPS,

        # LR được quản lý bởi custom configure_optimizers — giá trị dưới chỉ
        # là fallback nếu dùng default module
        lr                = Cfg.LR_HEAD,
        lr_encoder        = Cfg.LR_BACKBONE,

        resolution        = Cfg.RESOLUTION,
        weight_decay      = Cfg.WEIGHT_DECAY,
        use_ema           = Cfg.USE_EMA,
        amp               = Cfg.AMP,

        # Early stopping
        early_stopping              = True,
        early_stopping_patience     = Cfg.EARLY_STOP_PATIENCE,
        early_stopping_min_delta    = Cfg.EARLY_STOP_MIN_DELTA,
        early_stopping_use_ema      = True,

        # Augmentation
        aug_config        = Cfg.AUG_CONFIG,

        # Logging
        tensorboard         = True,
        checkpoint_interval = 5,
        progress_bar        = "rich",   # Hiện thanh tiến trình mỗi step (rich | tqdm | None)
        train_log_on_step   = True,     # Log loss/LR tại mỗi step thay vì chỉ cuối epoch
        gradient_checkpointing=True,
    )

    # ── Build modules ──────────────────────────────────────────────────────
    module = TwoPhaseModelModule(
        model_config,
        train_config,
        freeze_epochs = active_freeze_epochs,
        warmup_epochs = Cfg.WARMUP_EPOCHS,
        include_backbone_group = include_backbone_group_on_init,
    )
    datamodule = RFDETRDataModule(model_config, train_config)

    # In ra thông tin model
    print_model_groups(module)

    # ── Build callbacks ────────────────────────────────────────────────────
    two_phase_cb   = TwoPhaseCallback(
        freeze_epochs=active_freeze_epochs,
        batch_size_phase1=active_batch_size_phase1,
        batch_size_phase2=active_batch_size_phase2,
    )
    phase2_es_cb   = Phase2EarlyStoppingCallback(freeze_epochs=active_freeze_epochs)
    gpu_memory_cb  = GPUMemoryCallback(every_n_epochs=5)

    # ── Build trainer ──────────────────────────────────────────────────────
    # build_trainer tự động thêm COCOEvalCallback, EMACallback, EarlyStoppingCallback
    try:
        trainer = build_trainer(
            train_config,
            model_config,
            # Thêm callback tùy chỉnh vào trainer (nếu API hỗ trợ)
            extra_callbacks=[two_phase_cb],
            **active_trainer_overrides,
        )
    except TypeError as exc:
        if "extra_callbacks" not in str(exc):
            raise
        log.info("build_trainer() không hỗ trợ 'extra_callbacks' trong version hiện tại. Dùng fallback attach callback thủ công.")
        trainer = build_trainer(train_config, model_config, **active_trainer_overrides)

    # Ensure TwoPhaseCallback và GPUMemoryCallback luôn được gắn vào trainer
    if not any(isinstance(cb, TwoPhaseCallback) for cb in trainer.callbacks):
        trainer.callbacks.append(two_phase_cb)
        log.info("  TwoPhaseCallback added to trainer.")
    if not any(isinstance(cb, Phase2EarlyStoppingCallback) for cb in trainer.callbacks):
        trainer.callbacks.append(phase2_es_cb)
        log.info("  Phase2EarlyStoppingCallback added to trainer.")
    if not any(isinstance(cb, GPUMemoryCallback) for cb in trainer.callbacks):
        trainer.callbacks.append(gpu_memory_cb)
        log.info("  GPUMemoryCallback added to trainer.")

    # ── Start training ─────────────────────────────────────────────────────
    log.info("Starting training...")
    log.info("")
    trainer.fit(
        module,
        datamodule,
        ckpt_path=resume,   # None = fresh start, hoặc path để resume
    )

    log.info("")
    log.info("✓ Training complete.")
    log.info(f"  Best checkpoint: {resolved_output_dir / 'checkpoint_best_total.pth'}")


# ══════════════════════════════════════════════
# ALTERNATIVE: Dùng high-level API nếu Custom Training API không khả dụng
# ══════════════════════════════════════════════

def main_highevel_api():
    """
    Phương án dự phòng: dùng model.train() thông thường với callback inject.
    Không có cosine warmup custom, nhưng vẫn có 2-phase freeze/unfreeze.
    """
    from rfdetr import RFDETRMedium

    enable_coco_numeric_string_patch()
    resolved_output_dir = _resolve_output_dir(Cfg.OUTPUT_DIR)

    model = RFDETRMedium(num_classes=Cfg.NUM_CLASSES, pretrained=True)

    model.train(
        dataset_dir       = Cfg.DATASET_DIR,
        output_dir        = str(resolved_output_dir),
        epochs            = Cfg.TOTAL_EPOCHS,
        batch_size        = Cfg.BATCH_SIZE_UNFREEZE,
        grad_accum_steps  = Cfg.GRAD_ACCUM_STEPS,
        lr                = Cfg.LR_HEAD,
        lr_encoder        = Cfg.LR_BACKBONE,
        resolution        = Cfg.RESOLUTION,
        weight_decay      = Cfg.WEIGHT_DECAY,
        use_ema           = Cfg.USE_EMA,
        amp               = Cfg.AMP,
        early_stopping              = True,
        early_stopping_patience     = Cfg.EARLY_STOP_PATIENCE,
        early_stopping_use_ema      = True,
        aug_config        = Cfg.AUG_CONFIG,
        tensorboard       = True,
        checkpoint_interval = 5,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RF-DETR Two-Phase Fine-Tuning")
    parser.add_argument("--resume",   type=str, default=None,
                        help="Path to checkpoint.pth để resume training")
    parser.add_argument("--tuning",   type=str, default=None,
                        help="Path to pretrained checkpoint (.pth) for weights-only initialization")
    parser.add_argument("--fallback", action="store_true",
                        help="Dùng high-level API thay vì Custom Training API")
    parser.add_argument("--quick", action="store_true",
                        help="Chạy smoke test nhanh (new run: fast_dev_run=2; resume: limit_*_batches=2)")
    parser.add_argument("--fast-dev-run", type=int, default=None,
                        help="PTL fast_dev_run: số batch train/val chạy để smoke test nhanh")
    parser.add_argument("--limit-train-batches", type=float, default=None,
                        help="Giới hạn train batches mỗi epoch (float=%%, int=số batch)")
    parser.add_argument("--limit-val-batches", type=float, default=None,
                        help="Giới hạn val batches mỗi epoch (float=%%, int=số batch)")
    parser.add_argument("--num-sanity-val-steps", type=int, default=None,
                        help="Số bước sanity validation trước train")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Override TOTAL_EPOCHS để test nhanh")
    parser.add_argument("--freeze-epochs", type=int, default=None,
                        help="Override FREEZE_EPOCHS (dùng 0 để vào phase 2 ngay epoch đầu)")
    parser.add_argument("--batch-size-freeze", type=int, default=None,
                        help="Batch size cho phase 1 (backbone frozen)")
    parser.add_argument("--batch-size-unfreeze", type=int, default=None,
                        help="Batch size cho phase 2 (full fine-tune)")
    args = parser.parse_args()

    if args.quick:
        if args.resume is None:
            if args.fast_dev_run is None:
                args.fast_dev_run = 2
            if args.max_epochs is None:
                args.max_epochs = 1
        else:
            # Resume + fast_dev_run sẽ gây lỗi max_epochs=1 trong Lightning.
            # Dùng limit batches để vẫn test nhanh mà không phá resume state.
            if args.fast_dev_run is None and args.limit_train_batches is None:
                args.limit_train_batches = 2
            if args.fast_dev_run is None and args.limit_val_batches is None:
                args.limit_val_batches = 2
        if args.freeze_epochs is None:
            args.freeze_epochs = 0
        if args.num_sanity_val_steps is None:
            args.num_sanity_val_steps = 0

    trainer_overrides: dict[str, Any] = {}
    if args.fast_dev_run is not None:
        trainer_overrides["fast_dev_run"] = args.fast_dev_run
    if args.limit_train_batches is not None:
        trainer_overrides["limit_train_batches"] = args.limit_train_batches
    if args.limit_val_batches is not None:
        trainer_overrides["limit_val_batches"] = args.limit_val_batches
    if args.num_sanity_val_steps is not None:
        trainer_overrides["num_sanity_val_steps"] = args.num_sanity_val_steps

    if args.fallback:
        log.info("Running with high-level API (fallback mode)...")
        main_highevel_api()
    else:
        main(
            resume=args.resume,
            tuning=args.tuning,
            freeze_epochs_override=args.freeze_epochs,
            max_epochs_override=args.max_epochs,
            batch_size_freeze_override=args.batch_size_freeze,
            batch_size_unfreeze_override=args.batch_size_unfreeze,
            trainer_overrides=trainer_overrides,
        )