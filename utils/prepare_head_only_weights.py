#!/usr/bin/env python3
"""
Convert 2-class (person+head) pretrained checkpoints to 1-class (head-only)
by moving head weights to index 0 and truncating classification heads.

Used for checkpoints pretrained on CrowdHuman (person + head).
After conversion, index 0 becomes "head" for our single-class dataset.
"""

import torch
import os
from pathlib import Path

from rich import print
from rich.console import Console


console = Console()


def prepare_weights(input_path: str, output_path: str) -> None:
    """
    Convert checkpoint from 2-class to 1-class head detection.

    Logic:
        - Move head class weights (index 1) → position 0
        - Truncate classification heads to 1 class
        - Special handling for denoising_class_embed (needs 2 classes)

    Args:
        input_path: Path to the input checkpoint (.pth)
        output_path: Path to save the converted checkpoint
    """
    if not os.path.exists(input_path):
        console.print(f"[yellow]Skipping[/yellow] {input_path} (not found)")
        return

    console.print(f"[blue]Processing[/blue] {input_path}...")

    ckpt = torch.load(input_path, map_location="cpu", weights_only=False)

    # Support both RF-DETR ("model" key) and RT-DETRv4 (direct state_dict) formats
    state_dict = ckpt["model"] if "model" in ckpt else ckpt

    modified = False
    for k, v in state_dict.items():
        if not any(x in k for x in ["score_head", "class_embed"]):
            continue

        if len(v.shape) == 0 or v.shape[0] < 2:
            continue

        # Move head weights (original index 1) to index 0
        new_v = v.clone()
        new_v[0] = v[1]

        if "denoising_class_embed" in k:
            state_dict[k] = new_v[:2]
            console.print(f"  [cyan]→[/cyan] Moved + truncated denoising: [bold]{k}[/bold]")
        else:
            state_dict[k] = new_v[:1]
            console.print(f"  [cyan]→[/cyan] Moved + truncated: [bold]{k}[/bold]")

        modified = True

    if not modified:
        console.print("[yellow]Warning:[/yellow] No classification head keys found!")

    torch.save(ckpt, output_path)
    console.print(f"[green]Saved[/green] to [bold]{output_path}[/bold]\n")


if __name__ == "__main__":
    Path("pretrained/head_first").mkdir(parents=True, exist_ok=True)

    console.print("[bold magenta]Converting 2-class → 1-class head checkpoints[/bold magenta]\n")

    prepare_weights(
        "pretrained/best_stg2.pth",
        "pretrained/head_first/best_stg2_head.pth",
    )
    prepare_weights(
        "pretrained/best_stg2_dinov3b.pth",
        "pretrained/head_first/best_stg2_dinov3b_head.pth",
    )
    prepare_weights(
        "pretrained/checkpoint_best_total.pth",
        "pretrained/head_first/checkpoint_best_total_head.pth",
    )

    console.print("[bold green]All checkpoints converted successfully![/bold green]")