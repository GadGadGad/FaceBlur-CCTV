#!/usr/bin/env python3
"""
Unified Face Anonymization Inference Pipeline
=============================================
Supports YOLO, RT-DETRv4, DEIMv2, and RF-DETR.
Features: Video I/O, ByteTrack, advanced anonymization (pixelate/blur/ellipse).
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from rich.console import Console
from rich.progress import track
from tqdm import tqdm

# Import utilities
from utils.head_utils import load_config_with_base, with_common_defaults
from utils.anonymize_utils import expand_box, apply_anonymization, OneEuroFilter
from utils.model_factory import get_model

# Patch for ByteTrack (numpy compatibility)
np.float = float
from yolox.tracker.byte_tracker import BYTETracker


def run_pipeline(cfg_path: str | Path | None = None) -> None:
    console = Console()

    # 1. Load Configuration
    default_cfg = Path("configs/rtdetrv4_head.yaml")
    raw_cfg = load_config_with_base(
        default_cfg, "FACEBLUR_CONFIG", "Inference"
    )
    cfg = with_common_defaults(raw_cfg)

    console.print(f"[bold blue]Initializing {cfg.get('MODEL_FAMILY', 'rtdetrv4')} model...[/bold blue]")

    # 2. Initialize Model
    model = get_model(cfg)

    # 3. Initialize Tracker (ByteTrack)
    tracker_cfg = cfg.get("TRACKER", {})

    class TrackerArgs:
        track_thresh = tracker_cfg.get("track_thresh", 0.5)
        track_buffer = tracker_cfg.get("track_buffer", 30)
        match_thresh = tracker_cfg.get("match_thresh", 0.8)
        aspect_ratio_thresh = tracker_cfg.get("aspect_ratio_thresh", 1.6)
        min_box_area = tracker_cfg.get("min_box_area", 10)
        mot20 = tracker_cfg.get("mot20", False)

    tracker = BYTETracker(TrackerArgs(), frame_rate=30)

    # 4. Video I/O
    input_video = cfg.get("INPUT_VIDEO") or cfg.get("VIDEO_PATH")
    output_video = cfg.get("OUTPUT_VIDEO") or cfg.get("OUTPUT_PATH")

    if not input_video:
        console.print("[red]ERROR: No input video specified (INPUT_VIDEO or VIDEO_PATH)[/red]")
        return
    if not output_video:
        console.print("[red]ERROR: No output video specified (OUTPUT_VIDEO or OUTPUT_PATH)[/red]")
        return

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        console.print(f"[red]ERROR: Could not open video: {input_video}[/red]")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker.frame_rate = fps

    # Output writer
    output_path = Path(output_video)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    console.print(f"[green]Input:[/]  {input_video}  ({width}x{height} @ {fps:.1f} FPS)")
    console.print(f"[green]Output:[/] {output_video}")
    console.print(
        f"[green]Mode:[/] {cfg['ANONYMIZATION_MODE']} | "
        f"Shape: {cfg['ANONYMIZATION_SHAPE']}\n"
    )

    # 5. Main Processing Loop
    start_time = time.time()
    track_filters = {} # {track_id: [filter_x, filter_y, filter_w, filter_h]}
    
    try:
        for frame_idx in track(range(total_frames), description="Processing video"):
            ret, frame = cap.read()
            if not ret:
                break

            # Detect
            dets = model.detect(frame, conf_thres=cfg["CONF_THRES"])

            # Track
            online_targets = tracker.update(
                torch.from_numpy(dets[:, :5]) if len(dets) > 0 else torch.empty((0, 5)),
                [height, width],
                [height, width],
            )

            # Active IDs in this frame
            current_ids = set()

            # Anonymize tracked heads
            for t in online_targets:
                tlwh = t.tlwh
                tid = t.track_id
                current_ids.add(tid)

                x1, y1, w_box, h_box = tlwh

                # Temporal Smoothing (One-Euro Filter) we cam use Kalman Filter but it's overkill
                if cfg.get("SMOOTHING_ENABLED", True):
                    if tid not in track_filters:
                        min_cutoff = cfg.get("SMOOTHING_MIN_CUTOFF", 0.5)
                        beta = cfg.get("SMOOTHING_BETA", 0.005)
                        track_filters[tid] = [
                            OneEuroFilter(fps, mincutoff=min_cutoff, beta=beta), # x
                            OneEuroFilter(fps, mincutoff=min_cutoff, beta=beta), # y
                            OneEuroFilter(fps, mincutoff=min_cutoff*2, beta=beta*2), # w
                            OneEuroFilter(fps, mincutoff=min_cutoff*2, beta=beta*2)  # h
                        ]
                    
                    # Apply smoothing
                    x1 = track_filters[tid][0](x1)
                    y1 = track_filters[tid][1](y1)
                    w_box = track_filters[tid][2](w_box)
                    h_box = track_filters[tid][3](h_box)

                x2 = x1 + w_box
                y2 = y1 + h_box

                # Expand and anonymize
                x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, width, height, cfg)
                apply_anonymization(frame, int(x1), int(y1), int(x2), int(y2), cfg)

                # Optional overlays (Box and Track ID)
                if cfg.get("DRAW_BOX", False):
                    color = tuple(cfg.get("BOX_COLOR", (0, 255, 0)))
                    thickness = cfg.get("BOX_THICKNESS", 2)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)

                if cfg.get("DRAW_TRACK_ID", False) or cfg.get("DRAW_CONFIDENCE", False):
                    label_parts = []
                    if cfg.get("DRAW_TRACK_ID", False):
                        label_parts.append(f"ID:{tid}")
                    if cfg.get("DRAW_CONFIDENCE", False):
                        # t.score is the detection confidence preserved by the tracker
                        label_parts.append(f"{t.score:.2f}")
                    
                    label = " | ".join(label_parts)
                    color = tuple(cfg.get("BOX_COLOR", (0, 255, 0)))
                    cv2.putText(
                        frame,
                        label,
                        (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        cfg.get("TEXT_SCALE", 0.5),
                        color,
                        cfg.get("TEXT_THICKNESS", 1),
                    )

            # Cleanup old filters periodically to save memory
            if frame_idx % 100 == 0 and current_ids:
                max_id = max(current_ids)
                for tid in list(track_filters.keys()):
                    if tid not in current_ids and tid < max_id - 100:
                        del track_filters[tid]

            out.write(frame)

    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user. Saving progress...[/yellow]")
    finally:
        cap.release()
        out.release()

    duration = time.time() - start_time
    console.print(
        f"\n[bold green]DONE[/bold green] — "
        f"Processed {total_frames} frames in {duration:.2f}s "
        f"({total_frames / duration:.2f} FPS)"
        f"\n[bold green]The video is saved as [/bold green]{output_video}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Face Anonymization Inference Pipeline"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to inference config (overrides FACEBLUR_CONFIG env var)",
    )
    args = parser.parse_args()

    run_pipeline(cfg_path=args.config)


if __name__ == "__main__":
    main()