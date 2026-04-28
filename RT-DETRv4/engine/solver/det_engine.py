"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import sys
import math
from typing import Iterable

import torch
import torch.amp
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils

def _compute_encoder_transformer_grad_percentage(model: torch.nn.Module) -> float:
    """Compute percentage of gradients attributed to encoder transformer only.
    This avoids collecting/printing any other stats for speed.
    """
    total_l1 = 0.0
    enc_l1 = 0.0
    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        val = grad.detach().abs().sum().item()
        total_l1 += val
        # Support both DDP ('module.') and non-DDP naming
        if name.startswith('module.encoder.encoder'):
            enc_l1 += val
    if total_l1 <= 0.0 or not math.isfinite(total_l1):
        return 0.0
    return 100.0 * enc_l1 / total_l1


def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()

    print_freq = kwargs.get('print_freq', 10)
    writer: SummaryWriter = kwargs.get('writer', None)
    ema: ModelEMA = kwargs.get('ema', None)
    scaler: GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler: Warmup = kwargs.get('lr_warmup_scheduler', None)
    teacher_model = kwargs.get('teacher_model', None)

    # Gradient Analysis
    encoder_grad_percentages = []
    cur_iters = epoch * len(data_loader)

    # ── Smoothed tracking for ALL losses (returned for checkpointing) ──
    _full_metric_logger = MetricLogger(delimiter="  ")

    # ── Rich progress bar (only on main process) ──
    _use_rich = dist_utils.is_main_process()
    if _use_rich:
        try:
            from rich.progress import (
                Progress, BarColumn, TextColumn, TimeRemainingColumn,
                MofNCompleteColumn, SpinnerColumn,
            )
            from rich.table import Table
            from rich.console import Console
            from rich.text import Text

            console = Console()

            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Epoch {task.fields[epoch]}"),
                BarColumn(bar_width=30),
                MofNCompleteColumn(),
                TextColumn("•"),
                TimeRemainingColumn(),
                TextColumn("•"),
                TextColumn("[green]loss={task.fields[loss]:.4f}"),
                TextColumn("[cyan]mal={task.fields[mal]:.4f}"),
                TextColumn("[yellow]bbox={task.fields[bbox]:.4f}"),
                TextColumn("[magenta]giou={task.fields[giou]:.4f}"),
                TextColumn("[red]fgl={task.fields[fgl]:.4f}"),
                TextColumn("[dim]lr={task.fields[lr]:.6f}"),
                TextColumn("[dim]mem={task.fields[mem]:.0f}MB"),
                console=console,
                refresh_per_second=4,
            )

            task_id = progress.add_task(
                "train",
                total=len(data_loader),
                epoch=epoch,
                loss=0.0, mal=0.0, bbox=0.0, giou=0.0, fgl=0.0,
                lr=0.0, mem=0.0,
            )
            progress.start()
        except ImportError:
            _use_rich = False

    if not _use_rich:
        # Fallback: use original MetricLogger
        metric_logger = MetricLogger(delimiter="  ")
        metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))

    total_steps = len(data_loader)
    for i, (samples, targets) in enumerate(data_loader):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        global_step = epoch * total_steps + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=total_steps)

        teacher_encoder_output_for_distillation = None
        if teacher_model is not None:
            with torch.no_grad():
                teacher_encoder_output_for_distillation = teacher_model(samples).detach()

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets,
                                teacher_encoder_output=teacher_encoder_output_for_distillation)

            if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():
                print(outputs['pred_boxes'])
                state = model.state_dict()
                new_state = {}
                for key, value in model.state_dict().items():
                    new_key = key.replace('module.', '')
                    state[new_key] = value
                new_state['model'] = state
                dist_utils.save_on_master(new_state, "./NaN.pth")

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()

            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            # Collect gradient
            if dist_utils.is_main_process() and hasattr(criterion, 'distill_adaptive_params') and \
               getattr(criterion, 'distill_adaptive_params') and \
               criterion.distill_adaptive_params.get('enabled', False):
                pct = _compute_encoder_transformer_grad_percentage(model)
                encoder_grad_percentages.append(pct)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            outputs = model(samples, targets=targets,
                            teacher_encoder_output=teacher_encoder_output_for_distillation)
            loss_dict = criterion(outputs, targets, **metas)

            loss: torch.Tensor = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()

            # Collect gradient
            if dist_utils.is_main_process() and hasattr(criterion, 'distill_adaptive_params') and \
               getattr(criterion, 'distill_adaptive_params') and \
               criterion.distill_adaptive_params.get('enabled', False):
                pct = _compute_encoder_transformer_grad_percentage(model)
                encoder_grad_percentages.append(pct)

            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            optimizer.step()

        # ema
        if ema is not None:
            ema.update(model)

        if self_lr_scheduler:
            optimizer = lr_scheduler.step(cur_iters + i, optimizer)
        else:
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not torch.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        # ── Update display ──
        _lv = loss_value.item() if hasattr(loss_value, 'item') else float(loss_value)
        _cur_lr = optimizer.param_groups[0]["lr"]

        # Track ALL metrics (for TensorBoard + final stats)
        _full_metric_logger.update(loss=loss_value, lr=_cur_lr, **loss_dict_reduced)

        if _use_rich:
            _mem = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0
            progress.update(
                task_id,
                advance=1,
                loss=_lv,
                mal=loss_dict_reduced.get('loss_mal', torch.tensor(0.0)).item(),
                bbox=loss_dict_reduced.get('loss_bbox', torch.tensor(0.0)).item(),
                giou=loss_dict_reduced.get('loss_giou', torch.tensor(0.0)).item(),
                fgl=loss_dict_reduced.get('loss_fgl', torch.tensor(0.0)).item(),
                lr=_cur_lr,
                mem=_mem,
            )
        else:
            _main = {k: v for k, v in loss_dict_reduced.items()
                     if k in {'loss_mal', 'loss_bbox', 'loss_giou', 'loss_fgl', 'loss_ddf'}}
            metric_logger.update(loss=loss_value, **_main)
            metric_logger.update(lr=_cur_lr)
            if i % print_freq == 0 or i == total_steps - 1:
                print(f"Epoch [{epoch}] [{i}/{total_steps}]  loss={_lv:.4f}  lr={_cur_lr:.6f}")

        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            writer.add_scalar('Loss/total', _lv, global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)

    # ── Cleanup ──
    if _use_rich:
        progress.stop()
        # Print epoch summary
        avg_loss = _full_metric_logger.meters['loss'].global_avg if 'loss' in _full_metric_logger.meters else 0
        console.print(
            f"  [bold green]Epoch {epoch}[/]  "
            f"avg_loss=[cyan]{avg_loss:.4f}[/]  "
            f"lr=[dim]{_cur_lr:.6f}[/]  "
            f"mem=[dim]{_mem:.0f}MB[/]"
        )

    # gather the stats from all processes
    _full_metric_logger.synchronize_between_processes()
    return {k: meter.global_avg for k, meter in _full_metric_logger.meters.items()}, encoder_grad_percentages


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, data_loader, coco_evaluator: CocoEvaluator, device):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    iou_types = coco_evaluator.iou_types

    # Remap the label to category
    if hasattr(data_loader.dataset, 'label2category') and not postprocessor.remap_mscoco_category:
        postprocessor._label2category = data_loader.dataset.label2category

    # ── Rich progress bar ──
    _use_rich = dist_utils.is_main_process()
    if _use_rich:
        try:
            from rich.progress import (
                Progress, BarColumn, TextColumn, TimeRemainingColumn,
                MofNCompleteColumn, SpinnerColumn,
            )
            from rich.table import Table
            from rich.console import Console
            from rich.panel import Panel

            console = Console()

            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold cyan]Validating"),
                BarColumn(bar_width=30),
                MofNCompleteColumn(),
                TextColumn("•"),
                TimeRemainingColumn(),
                TextColumn("[dim]mem={task.fields[mem]:.0f}MB"),
                console=console,
                refresh_per_second=4,
            )

            task_id = progress.add_task("eval", total=len(data_loader), mem=0.0)
            progress.start()
        except ImportError:
            _use_rich = False

    for samples, targets in data_loader:
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

        results = postprocessor(outputs, orig_target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        if _use_rich:
            _mem = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0
            progress.update(task_id, advance=1, mem=_mem)

    if _use_rich:
        progress.stop()

    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    # ── Pretty metrics table ──
    if _use_rich and 'coco_eval_bbox' in stats:
        s = stats['coco_eval_bbox']
        # COCO stats order: AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl
        # Extended stats (14 entries): ..., AP50_AR, AP75_AR
        table = Table(title="📊 Validation Metrics", show_header=True, header_style="bold green",
                      border_style="dim", pad_edge=False)
        table.add_column("Metric", style="cyan", width=14)
        table.add_column("Value", style="bold white", justify="right", width=8)

        P = s[1]  # mAP@50 (Precision proxy)
        R = s[8]  # AR@100 (Recall proxy)
        F1 = 2 * (P * R) / (P + R + 1e-8) if (P + R) > 0 else 0.0

        metric_names = [
            ("mAP",       s[0]),
            ("mAP@50",    s[1]),
            ("mAP@75",    s[2]),
            ("F1 Score",  F1),
            ("AP (small)", s[3]),
            ("AP (med)",   s[4]),
            ("AP (large)", s[5]),
            ("AR@1",      s[6]),
            ("AR@10",     s[7]),
            ("AR@100",    s[8]),
            ("AR (small)", s[9]),
            ("AR (med)",   s[10]),
            ("AR (large)", s[11]),
        ]

        for name, val in metric_names:
            color = "green" if val > 0.5 else ("yellow" if val > 0.2 else "red")
            table.add_row(name, f"[{color}]{val:.4f}[/]")

        console.print(table)

    return stats, coco_evaluator
