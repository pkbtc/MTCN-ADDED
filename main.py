from __future__ import annotations

import argparse
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

# Reduce CUDA allocator fragmentation (recommended by PyTorch for <8 GB GPUs).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import autocast
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from mtcnet.data import (
    SignVideoDataset,
    collate_sign_videos,
    load_frames,
    preprocess_frames,
    read_vocabulary,
)
from mtcnet.decoding import ids_to_tokens
from mtcnet.model import MTCNet, MTCNetConfig, count_parameters


class Logger:
    """Writes timestamped log lines to stdout and optionally a log file."""

    def __init__(self, log_file: str | Path | None = None) -> None:
        self._file: TextIO | None = None
        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(log_path, "w", encoding="utf-8", buffering=1)
            self.info(f"Log file: {log_path.resolve()}")

    def _ts(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def info(self, msg: str) -> None:
        line = f"[{self._ts()}] {msg}"
        print(line, flush=True)
        if self._file is not None:
            self._file.write(line + "\n")

    def separator(self, char: str = "─", width: int = 72) -> None:
        self.info(char * width)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def _gpu_mem_str(device: torch.device) -> str:
    """Return a human-readable GPU memory string, or empty string on CPU."""
    if device.type != "cuda":
        return ""
    alloc = torch.cuda.memory_allocated(device) / 1024**3
    reserved = torch.cuda.memory_reserved(device) / 1024**3
    return f"  gpu {alloc:.2f}/{reserved:.2f} GB"


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _model_config_from_args(args: argparse.Namespace, vocab_size: int) -> MTCNetConfig:
    return MTCNetConfig(
        vocab_size=vocab_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_transformer_layers=args.transformer_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        temporal_kernel=args.temporal_kernel,
        gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
        max_cfmr_positions=getattr(args, "max_cfmr_positions", 1024),
    )


def _load_checkpoint(
    checkpoint_path: str | Path,
    map_location: torch.device,
) -> tuple[MTCNet, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    if "config" not in checkpoint or "model" not in checkpoint:
        raise ValueError("checkpoint must contain 'config' and 'model' keys")
    config = MTCNetConfig.from_dict(checkpoint["config"])
    model = MTCNet(config)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def run_smoke_test(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = _device(args.device)
    config = MTCNetConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_transformer_layers=args.transformer_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        temporal_kernel=args.temporal_kernel,
        max_cfmr_positions=args.max_cfmr_positions,
    )
    model = MTCNet(config).to(device)
    model.train()

    video = torch.randn(args.batch_size, args.frames, 3, args.height, args.width, device=device)
    lengths = torch.full((args.batch_size,), args.frames, dtype=torch.long, device=device)
    target_lengths = torch.randint(1, max(2, args.frames // 2), (args.batch_size,), device=device)
    targets = torch.cat(
        [
            torch.randint(1, args.vocab_size + 1, (int(length),), device=device)
            for length in target_lengths
        ]
    )

    logits, output_lengths = model(video, lengths)
    loss, loss_parts = model.mtc_loss(video, lengths, targets, target_lengths)
    loss.backward()
    predictions = model.predict(video[:1], lengths[:1], beam_width=args.beam_width)

    print("Smoke test passed")
    print(f"  logits: {tuple(logits.shape)}")
    print(
        "  loss: "
        f"{loss.item():.4f} "
        f"(encoding {loss_parts['visual_encoding'].item():.4f}, "
        f"alignment {loss_parts['visual_alignment'].item():.4f})"
    )
    print(f"  trainable parameters: {count_parameters(model):,}")
    print(f"  decoded sample ids: {predictions[0]}")


def _lr_for_epoch(args: argparse.Namespace, epoch: int) -> float:
    if epoch <= args.warmup_epochs:
        progress = epoch / max(1, args.warmup_epochs)
        return args.warmup_start_lr + progress * (args.lr - args.warmup_start_lr)
    cosine_epochs = max(1, args.cosine_epochs)
    progress = min(1.0, (epoch - args.warmup_epochs) / cosine_epochs)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))


def run_train(args: argparse.Namespace) -> None:  # noqa: C901
    log = Logger(getattr(args, "log_file", None))
    device = _device(args.device)

    log.separator("=")
    log.info("MTCNet Training Start")
    log.separator("=")
    log.info(f"Device       : {device}")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
        total_mem = torch.cuda.get_device_properties(device).total_memory / 1024**3
        log.info(f"GPU          : {gpu_name}  ({total_mem:.1f} GB VRAM)")
    log.info(f"Manifest     : {args.manifest}")
    log.info(f"Vocab        : {args.vocab}")
    log.info(f"Batch size   : {args.batch_size}")
    log.info(f"Epochs       : {args.epochs}")
    log.info(f"LR           : {args.lr}  (warmup {args.warmup_epochs} ep, cosine {args.cosine_epochs} ep)")
    log.separator()

    vocabulary = read_vocabulary(args.vocab)
    config = _model_config_from_args(args, len(vocabulary))
    model = MTCNet(config).to(device)

    num_params = count_parameters(model)
    log.info(f"Vocab size   : {len(vocabulary)}")
    log.info(f"Parameters   : {num_params:,}")
    log.separator()

    # ── Resume (model weights only — keeps VRAM low) ───────────────────────
    start_epoch = 1
    best_loss = float("inf")
    resume_path = getattr(args, "resume", None)
    if resume_path:
        log.info(f"Resuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_loss = ckpt.get("loss", float("inf"))
        log.info(f"Continuing from epoch {start_epoch}  (best loss so far: {best_loss:.4f})")
    log.separator()

    dataset = SignVideoDataset(
        args.manifest,
        vocabulary,
        train=True,
        root=args.root,
        max_frames=args.max_frames,
        resize_size=args.resize_size,
        crop_size=args.crop_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_sign_videos,
        pin_memory=device.type == "cuda",
    )
    log.info(f"Dataset size : {len(dataset)} samples  ({len(loader)} steps/epoch)")
    log.separator()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    use_amp = getattr(args, "amp", False) and device.type == "cuda"
    scaler = GradScaler(device="cuda", enabled=use_amp)
    if use_amp:
        log.info("AMP          : enabled (float16 forward passes)")
    if getattr(args, "gradient_checkpointing", False):
        log.info("Grad ckpt    : enabled (recompute activations to save VRAM)")
    log.separator()

    train_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        lr = _lr_for_epoch(args, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        running_loss = 0.0
        running_enc = 0.0
        running_align = 0.0
        seen = 0

        if device.type == "cuda":
            torch.cuda.empty_cache()

        log.info(f"[EPOCH {epoch:03d}/{args.epochs}] lr={lr:.2e}")

        for batch_index, batch in enumerate(loader, start=1):
            videos = batch["videos"].to(device, non_blocking=True)
            video_lengths = batch["video_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            try:
                with autocast(device_type=device.type, enabled=use_amp):
                    loss, loss_parts = model.mtc_loss(videos, video_lengths, targets, target_lengths)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            except torch.cuda.OutOfMemoryError:
                log.info(f"  [OOM] step {batch_index:05d} — skipping batch and clearing cache")
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                del videos, video_lengths, targets, target_lengths
                continue

            batch_size = videos.shape[0]
            running_loss += loss.item() * batch_size
            running_enc += loss_parts["visual_encoding"].item() * batch_size
            running_align += loss_parts["visual_alignment"].item() * batch_size
            seen += batch_size

            # Free tensors promptly so the CUDA allocator can reuse the memory
            del videos, video_lengths, targets, target_lengths, loss, loss_parts

            # Periodically flush the CUDA cache to prevent reserved-but-free
            # memory from accumulating past the physical VRAM limit on small GPUs.
            if device.type == "cuda" and batch_index % args.cache_clear_every == 0:
                torch.cuda.empty_cache()

            if batch_index % args.log_every == 0:
                avg_loss = running_loss / max(1, seen)
                avg_enc = running_enc / max(1, seen)
                avg_align = running_align / max(1, seen)
                elapsed_ep = time.time() - epoch_start
                spd = seen / max(1e-6, elapsed_ep)
                gpu_str = _gpu_mem_str(device)
                log.info(
                    f"  step {batch_index:05d}/{len(loader)} "
                    f"loss {avg_loss:.4f} "
                    f"enc {avg_enc:.4f} "
                    f"align {avg_align:.4f} "
                    f"spd {spd:.2f} samp/s"
                    f"{gpu_str}"
                )

        epoch_time = time.time() - epoch_start
        epoch_loss = running_loss / max(1, seen)
        epoch_enc = running_enc / max(1, seen)
        epoch_align = running_align / max(1, seen)
        is_best = epoch_loss < best_loss
        if is_best:
            best_loss = epoch_loss

        checkpoint = {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "vocabulary": vocabulary,
            "epoch": epoch,
            "loss": epoch_loss,
        }
        torch.save(checkpoint, save_dir / f"mtcnet_epoch_{epoch:03d}.pt")
        torch.save(checkpoint, save_dir / "mtcnet_latest.pt")
        if is_best:
            torch.save(checkpoint, save_dir / "mtcnet_best.pt")

        elapsed_total = time.time() - train_start
        mins, secs = divmod(int(epoch_time), 60)
        total_h, total_m = divmod(int(elapsed_total), 3600)
        total_m //= 60
        gpu_str = _gpu_mem_str(device)
        best_tag = "  *** NEW BEST ***" if is_best else ""
        log.separator()
        log.info(
            f"EPOCH {epoch:03d}/{args.epochs} DONE "
            f"loss {epoch_loss:.4f} "
            f"enc {epoch_enc:.4f} "
            f"align {epoch_align:.4f} "
            f"time {mins:02d}m{secs:02d}s "
            f"total {total_h:02d}h{total_m:02d}m"
            f"{gpu_str}"
            f"{best_tag}"
        )
        log.separator()

    log.separator("=")
    log.info(f"Training complete. Best loss: {best_loss:.4f}  Checkpoints: {save_dir.resolve()}")
    log.separator("=")
    log.close()


def run_infer(args: argparse.Namespace) -> None:
    device = _device(args.device)
    if args.checkpoint:
        model, checkpoint = _load_checkpoint(args.checkpoint, device)
        vocabulary = checkpoint.get("vocabulary")
        if vocabulary is None:
            vocabulary = read_vocabulary(args.vocab)
    else:
        vocabulary = read_vocabulary(args.vocab)
        config = _model_config_from_args(args, len(vocabulary))
        model = MTCNet(config)
        print("Warning: running inference with random weights because no checkpoint was provided.")

    model = model.to(device)
    frames = load_frames(args.input, max_frames=args.max_frames)
    video = preprocess_frames(
        frames,
        train=False,
        resize_size=args.resize_size,
        crop_size=args.crop_size,
    ).unsqueeze(0)
    lengths = torch.tensor([video.shape[1]], dtype=torch.long)
    with torch.no_grad():
        ids = model.predict(video.to(device), lengths.to(device), beam_width=args.beam_width)
    tokens = ids_to_tokens(ids, vocabulary)
    print(" ".join(tokens[0]))


def add_model_args(parser: argparse.ArgumentParser, *, smoke_defaults: bool = False) -> None:
    parser.add_argument("--d-model", type=int, default=128 if smoke_defaults else 768)
    parser.add_argument("--nhead", type=int, default=4 if smoke_defaults else 8)
    parser.add_argument("--transformer-layers", type=int, default=1 if smoke_defaults else 4)
    parser.add_argument("--dim-feedforward", type=int, default=256 if smoke_defaults else 1536)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temporal-kernel", type=int, default=5)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MTCNet continuous sign language recognition")
    subparsers = parser.add_subparsers(dest="command")

    smoke = subparsers.add_parser("smoke-test", help="run a random forward/backward pass")
    add_model_args(smoke, smoke_defaults=True)
    smoke.add_argument("--device", default="auto")
    smoke.add_argument("--seed", type=int, default=7)
    smoke.add_argument("--vocab-size", type=int, default=32)
    smoke.add_argument("--batch-size", type=int, default=2)
    smoke.add_argument("--frames", type=int, default=6)
    smoke.add_argument("--height", type=int, default=96)
    smoke.add_argument("--width", type=int, default=96)
    smoke.add_argument("--beam-width", type=int, default=3)
    smoke.add_argument("--max-cfmr-positions", type=int, default=512)
    smoke.set_defaults(func=run_smoke_test)

    train = subparsers.add_parser("train", help="train from a CSV/TSV/JSONL manifest")
    add_model_args(train)
    train.add_argument("--manifest", required=True)
    train.add_argument("--vocab", required=True)
    train.add_argument("--root")
    train.add_argument("--device", default="auto")
    train.add_argument("--epochs", type=int, default=80)
    train.add_argument("--batch-size", type=int, default=2)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--max-frames", type=int)
    train.add_argument("--resize-size", type=int, default=256)
    train.add_argument("--crop-size", type=int, default=224)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--warmup-start-lr", type=float, default=1e-5)
    train.add_argument("--min-lr", type=float, default=1e-6)
    train.add_argument("--warmup-epochs", type=int, default=3)
    train.add_argument("--cosine-epochs", type=int, default=50)
    train.add_argument("--weight-decay", type=float, default=1e-2)
    train.add_argument("--grad-clip", type=float, default=5.0)
    train.add_argument("--save-dir", default="checkpoints")
    train.add_argument("--log-every", type=int, default=10)
    train.add_argument("--cache-clear-every", type=int, default=50,
                       help="flush CUDA memory cache every N steps to prevent VRAM fragmentation (default: 50)")
    train.add_argument("--log-file", default="logs/train.log",
                       help="path to write training log (default: logs/train.log)")
    train.add_argument("--resume", default=None, metavar="CHECKPOINT",
                       help="path to a checkpoint (.pt) to resume training from (loads model weights only)")
    train.add_argument("--amp", action="store_true",
                       help="enable automatic mixed precision (float16 forward passes, saves ~40%% VRAM)")
    train.add_argument("--gradient-checkpointing", action="store_true",
                       help="recompute activations during backward to save VRAM at the cost of ~20%% extra compute")
    train.add_argument("--max-cfmr-positions", type=int, default=1024,
                       help="max spatial positions for CFMR attention (lower = less VRAM, default 1024)")
    train.set_defaults(func=run_train)

    infer = subparsers.add_parser("infer", help="run CTC decoding on a video or frame folder")
    add_model_args(infer)
    infer.add_argument("--input", required=True)
    infer.add_argument("--vocab", required=True)
    infer.add_argument("--checkpoint")
    infer.add_argument("--device", default="auto")
    infer.add_argument("--beam-width", type=int, default=3)
    infer.add_argument("--max-frames", type=int)
    infer.add_argument("--resize-size", type=int, default=256)
    infer.add_argument("--crop-size", type=int, default=224)
    infer.set_defaults(func=run_infer)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        args = parser.parse_args(["smoke-test"])
    args.func(args)


if __name__ == "__main__":
    main()
