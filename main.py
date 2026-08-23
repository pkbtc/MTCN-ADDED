from __future__ import annotations

import argparse
import csv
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
from torch.cuda.amp import GradScaler  # torch.amp.GradScaler requires PyTorch >= 2.4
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
        num_decoder_layers=getattr(args, "num_decoder_layers", 2),
        linguistic_ctc_weight=getattr(args, "linguistic_ctc_weight", 1.0),
        pretrained_backbone=getattr(args, "pretrained_backbone", True),
        drop_path_rate=getattr(args, "drop_path_rate", 0.1),
        feature_dropout=getattr(args, "feature_dropout", 0.1),
        use_spatial_attention=getattr(args, "use_spatial_attention", True),
        temporal_stride=getattr(args, "temporal_stride", 2),
        multi_scale_kernels=tuple(getattr(args, "multi_scale_kernels", (3, 5, 7))),
        freeze_backbone_epochs=getattr(args, "freeze_backbone_epochs", 0),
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
        pretrained_backbone=False,   # never download weights during smoke test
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
        f"alignment {loss_parts['visual_alignment'].item():.4f}, "
        f"linguistic {loss_parts['linguistic'].item():.4f})"
    )
    print(f"  trainable parameters: {count_parameters(model):,}")
    print(f"  decoded sample ids: {predictions[0]}")


def _lr_for_epoch(args: argparse.Namespace, epoch: int, epoch_offset: int = 0) -> float:
    """Cosine-annealing LR with optional warm restart.

    When ``epoch_offset`` > 0 (set via ``--cosine-restart``), the schedule
    treats ``epoch_offset + 1`` as epoch 1, giving a fresh warmup + cosine
    decay cycle from any resume point.
    """
    adjusted = epoch - epoch_offset
    if adjusted <= args.warmup_epochs:
        progress = adjusted / max(1, args.warmup_epochs)
        return args.warmup_start_lr + progress * (args.lr - args.warmup_start_lr)
    cosine_epochs = max(1, args.cosine_epochs)
    progress = min(1.0, (adjusted - args.warmup_epochs) / cosine_epochs)
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))


def _wer_score(
    references: list[list[str]],
    hypotheses: list[list[str]],
) -> float:
    """Corpus-level WER (%) via Levenshtein edit distance."""
    total_S = total_D = total_I = total_N = 0
    for ref, hyp in zip(references, hypotheses):
        n, m = len(ref), len(hyp)
        # Dynamic programming on (substitutions, deletions, insertions)
        # Row 0: empty reference -> all insertions
        dp = [[(0, 0, i) for i in range(m + 1)]]
        for i in range(1, n + 1):
            # Column 0: empty hypothesis -> all deletions
            row = [(0, i, 0)] + [(10**9, 10**9, 10**9)] * m
            for j in range(1, m + 1):
                s, d, ins = dp[i - 1][j - 1]
                sub = (s, d, ins) if ref[i - 1] == hyp[j - 1] else (s + 1, d, ins)
                s2, d2, i2 = dp[i - 1][j];  delete = (s2, d2 + 1, i2)
                s3, d3, i3 = row[j - 1];    insert = (s3, d3, i3 + 1)
                row[j] = min(sub, delete, insert, key=lambda t: t[0] + t[1] + t[2])
            dp.append(row)
        S, D, I = dp[n][m]
        total_S += S; total_D += D; total_I += I; total_N += n
    N = max(1, total_N)
    return (total_S + total_D + total_I) / N * 100.0


@torch.no_grad()
def run_epoch_val(
    model: "MTCNet",
    loader: "DataLoader",
    vocabulary: list[str],
    device: torch.device,
    beam_width: int,
    log: Logger,
) -> float:
    """Run the full validation set after one training epoch and return WER (%).

    Uses the linguistic ensemble (0.5 visual + 0.5 linguistic log-probs) so
    the measured WER reflects the complete model, not just the visual head.
    """
    from mtcnet.decoding import beam_search_decode, greedy_decode, ids_to_tokens
    import torch.nn.functional as F

    model.eval()
    all_refs: list[list[str]] = []
    all_hyps: list[list[str]] = []
    total = len(loader.dataset)  # type: ignore[arg-type]
    seen = 0

    for batch in loader:
        videos = batch["videos"].to(device, non_blocking=True)
        video_lengths = batch["video_lengths"].to(device, non_blocking=True)

        try:
            # Linguistic ensemble: average visual + linguistic log-probs
            logits, lengths, ling_logits = model(videos, video_lengths, return_linguistic=True)
            combined = (
                0.5 * F.log_softmax(logits, dim=-1)
                + 0.5 * F.log_softmax(ling_logits, dim=-1)
            ).cpu()
            lengths = lengths.cpu()
        except torch.cuda.OutOfMemoryError:
            log.info("  [VAL OOM] batch skipped — reduce --val-batch-size")
            del videos, video_lengths
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        del videos, video_lengths, logits, ling_logits
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if beam_width > 1:
            pred_ids = beam_search_decode(combined, lengths, beam_width=beam_width)
        else:
            pred_ids = greedy_decode(combined, lengths)

        hyp_tokens = ids_to_tokens(pred_ids, vocabulary)
        all_hyps.extend(hyp_tokens)

        # Decode reference glosses from flat target tensor
        target_ids = batch["targets"]
        target_lengths = batch["target_lengths"]
        offset = 0
        for length in target_lengths.tolist():
            ids = target_ids[offset: offset + int(length)].tolist()
            all_refs.append([
                vocabulary[tid - 1] if 0 < tid <= len(vocabulary) else f"<{tid}>"
                for tid in ids
            ])
            offset += int(length)

        seen += len(hyp_tokens)
        log.info(f"  [VAL] {seen}/{total} samples evaluated...") if seen == total else None

    model.train()
    return _wer_score(all_refs, all_hyps)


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
    val_manifest = getattr(args, "val_manifest", None)
    if val_manifest:
        log.info(f"Val manifest : {val_manifest}  (WER evaluated after every epoch)")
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
    best_wer = float("inf")
    best_epoch_data: dict[str, Any] = {}   # full snapshot of the best WER epoch
    resume_path = getattr(args, "resume", None)
    if resume_path:
        log.info(f"Resuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_loss = ckpt.get("loss", float("inf"))
        log.info(f"Continuing from epoch {start_epoch}  (best loss so far: {best_loss:.4f})")
    log.separator()

    # NOTE: optimizer is created AFTER resume block; its state is loaded below.

    dataset = SignVideoDataset(
        args.manifest,
        vocabulary,
        train=True,
        root=args.root,
        max_frames=args.max_frames,
        resize_size=args.resize_size,
        crop_size=args.crop_size,
        filter_oov=True,
        temporal_mask_p=getattr(args, "temporal_mask_p", 0.0),
        temporal_mask_max_len=getattr(args, "temporal_mask_max_len", 10),
        random_erasing_p=getattr(args, "random_erasing_p", 0.0),
        temporal_scale_range=(
            getattr(args, "temporal_scale_min", 0.8),
            getattr(args, "temporal_scale_max", 1.2),
        ),
    )
    _persistent = args.num_workers > 0 and getattr(args, "persistent_workers", True)
    _prefetch   = 2 if _persistent else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_sign_videos,
        pin_memory=device.type == "cuda",
        persistent_workers=_persistent,
        prefetch_factor=_prefetch,
    )
    log.info(f"Dataset size : {len(dataset)} samples  ({len(loader)} steps/epoch)")

    # ── Optional validation loader (dev set) ─────────────────────────────
    val_loader = None
    if val_manifest:
        val_dataset = SignVideoDataset(
            val_manifest,
            vocabulary,
            train=False,
            root=args.root,
            max_frames=args.max_frames,
            resize_size=args.resize_size,
            crop_size=args.crop_size,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=getattr(args, "val_batch_size", 4),
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_sign_videos,
            pin_memory=device.type == "cuda",
            persistent_workers=_persistent,
            prefetch_factor=_prefetch,
        )
        log.info(f"Val set size : {len(val_dataset)} samples  ({len(val_loader)} steps/epoch)")

    log.separator()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # ── Restore optimizer state so momentum buffers are not cold-started ────
    if resume_path and "optimizer" in ckpt:  # type: ignore[possibly-undefined]
        optimizer.load_state_dict(ckpt["optimizer"])
        log.info("Optimizer state restored from checkpoint (momentum buffers preserved)")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Persistent CSV log for every epoch ──────────────────────────────────────
    history_path = save_dir / "epoch_history.csv"
    history_fields = ["epoch", "loss", "enc_loss", "align_loss", "ling_loss",
                      "val_wer", "is_best_wer", "epoch_time_s", "total_time_s", "lr",
                      "ling_weight", "gpu_mem_alloc_gb", "gpu_mem_reserved_gb"]
    file_mode = "a" if resume_path and history_path.exists() else "w"
    history_file = open(history_path, file_mode, newline="", encoding="utf-8")
    history_writer = csv.DictWriter(history_file, fieldnames=history_fields)
    if file_mode == "w":
        history_writer.writeheader()
    history_file.flush()
    log.info(f"Epoch history : {history_path.resolve()}")

    # ── Best-results log ──────────────────────────────────────────────────
    best_log_path = save_dir / "best_results.log"
    best_log_mode = "a" if resume_path and best_log_path.exists() else "w"
    best_log_file = open(best_log_path, best_log_mode, encoding="utf-8", buffering=1)
    log.info(f"Best results  : {best_log_path.resolve()}")
    log.separator()

    use_amp = getattr(args, "amp", False) and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    if use_amp:
        log.info("AMP          : enabled (float16 forward passes)")
    if getattr(args, "gradient_checkpointing", False):
        log.info("Grad ckpt    : enabled (recompute activations to save VRAM)")
    if config.use_spatial_attention:
        log.info("Spatial pool : attention-based (v3, preserves hand position)")
    if config.temporal_stride > 1:
        log.info(f"Temporal ds  : stride={config.temporal_stride}  (reduces CTC frame:label ratio)")
    if config.multi_scale_kernels:
        log.info(f"Multi-scale  : kernels={config.multi_scale_kernels}  (parallel temporal convolutions)")
    log.separator()

    # ── Cosine-restart offset ──────────────────────────────────────────────
    # When --cosine-restart is set, the LR schedule resets so that the
    # resume epoch is treated as epoch 0 (fresh warmup + cosine decay).
    _cosine_restart = getattr(args, "cosine_restart", False)
    epoch_offset = (start_epoch - 1) if (_cosine_restart and start_epoch > 1) else 0
    if epoch_offset > 0:
        log.info(f"Cosine restart : LR schedule offset by {epoch_offset} epochs (fresh warmup from epoch {start_epoch})")

    # ── Gradient accumulation ──────────────────────────────────────────────
    accum_steps = max(1, getattr(args, "grad_accum_steps", 1))
    effective_batch = args.batch_size * accum_steps
    if accum_steps > 1:
        log.info(f"Grad accum   : {accum_steps} steps  (effective batch size = {effective_batch})")

    # ── Label smoothing ────────────────────────────────────────────────────
    _label_smoothing = getattr(args, "label_smoothing", 0.0)
    if _label_smoothing > 0:
        log.info(f"Label smooth : {_label_smoothing}  (CTC confidence penalty)")

    train_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        lr = _lr_for_epoch(args, epoch, epoch_offset=epoch_offset)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()

        # ── Backbone freeze / unfreeze ─────────────────────────────────
        _freeze_epochs = getattr(config, "freeze_backbone_epochs", 0)
        if _freeze_epochs > 0:
            if epoch <= _freeze_epochs:
                for p in model.features.parameters():
                    p.requires_grad = False
                if epoch == start_epoch:
                    log.info(f"Backbone FROZEN for epochs 1–{_freeze_epochs}")
            elif epoch == _freeze_epochs + 1:
                for p in model.features.parameters():
                    p.requires_grad = True
                log.info(f"Backbone UNFROZEN at epoch {epoch}")
        running_loss = 0.0
        running_enc = 0.0
        running_align = 0.0
        running_ling = 0.0
        seen = 0
        # EMA for per-step loss display (alpha=0.98 ≈ last ~50-step window)
        ema_loss: float | None = None
        ema_enc:  float | None = None
        ema_align: float | None = None
        ema_ling:  float | None = None
        _ema_alpha = 0.98

        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ── Linguistic curriculum ──────────────────────────────────────────
        # Keep linguistic loss at 0 for the first warmup epochs so the visual
        # backbone can stabilise. Then linearly ramp to the full weight.
        _warmup = getattr(args, "linguistic_warmup_epochs", 3)
        _ramp = max(1, getattr(args, "linguistic_ramp_epochs", 5))
        if epoch <= _warmup:
            ling_weight = 0.0
        elif epoch <= _warmup + _ramp:
            ling_weight = ((epoch - _warmup) / _ramp) * args.linguistic_ctc_weight
        else:
            ling_weight = args.linguistic_ctc_weight

        log.info(f"[EPOCH {epoch:03d}/{args.epochs}] lr={lr:.2e}  ling_weight={ling_weight:.3f}")

        optimizer.zero_grad(set_to_none=True)
        _accum_count = 0   # track steps since last optimizer update

        for batch_index, batch in enumerate(loader, start=1):
            videos = batch["videos"].to(device, non_blocking=True)
            video_lengths = batch["video_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            try:
                with autocast(device_type=device.type, enabled=use_amp):
                    _ve_weight = getattr(args, "visual_encoding_weight", 1.0)
                    _va_weight = getattr(args, "visual_alignment_weight", 1.0)
                    loss, loss_parts = model.mtc_loss(
                        videos, video_lengths, targets, target_lengths,
                        visual_encoding_weight=_ve_weight,
                        visual_alignment_weight=_va_weight,
                        linguistic_ctc_weight=ling_weight,
                        label_smoothing=_label_smoothing,
                    )
                # Scale loss by accumulation steps for correct gradient magnitude
                scaler.scale(loss / accum_steps).backward()
                _accum_count += 1

                # Step optimizer every accum_steps or at end of epoch
                if _accum_count >= accum_steps or batch_index == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    _accum_count = 0
            except torch.cuda.OutOfMemoryError:
                log.info(f"  [OOM] step {batch_index:05d} — skipping batch and clearing cache")
                optimizer.zero_grad(set_to_none=True)
                _accum_count = 0
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                del videos, video_lengths, targets, target_lengths
                continue

            batch_size = videos.shape[0]
            _l  = loss.item()
            _e  = loss_parts["visual_encoding"].item()
            _a  = loss_parts["visual_alignment"].item()
            _li = loss_parts["linguistic"].item()
            running_loss  += _l  * batch_size
            running_enc   += _e  * batch_size
            running_align += _a  * batch_size
            running_ling  += _li * batch_size
            seen += batch_size

            # Update EMA (exponential moving average) for smooth per-step display.
            if ema_loss is None:
                ema_loss, ema_enc, ema_align, ema_ling = _l, _e, _a, _li
            else:
                ema_loss  = _ema_alpha * ema_loss  + (1 - _ema_alpha) * _l
                ema_enc   = _ema_alpha * ema_enc   + (1 - _ema_alpha) * _e
                ema_align = _ema_alpha * ema_align + (1 - _ema_alpha) * _a
                ema_ling  = _ema_alpha * ema_ling  + (1 - _ema_alpha) * _li

            # Free tensors promptly so the CUDA allocator can reuse the memory.
            del videos, video_lengths, targets, target_lengths, loss, loss_parts

            if batch_index % args.log_every == 0:
                elapsed_ep = time.time() - epoch_start
                spd = seen / max(1e-6, elapsed_ep)
                gpu_str = _gpu_mem_str(device)
                log.info(
                    f"  step {batch_index:05d}/{len(loader)} "
                    f"loss {ema_loss:.4f} "
                    f"enc {ema_enc:.4f} "
                    f"align {ema_align:.4f} "
                    f"ling {ema_ling:.4f} "
                    f"spd {spd:.2f} samp/s"
                    f"{gpu_str}"
                )

        epoch_time = time.time() - epoch_start
        epoch_loss = running_loss / max(1, seen)
        epoch_enc = running_enc / max(1, seen)
        epoch_align = running_align / max(1, seen)
        epoch_ling = running_ling / max(1, seen)
        is_best_loss = epoch_loss < best_loss
        if is_best_loss:
            best_loss = epoch_loss

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),   # saves momentum buffers for clean resume
            "config": config.to_dict(),
            "vocabulary": vocabulary,
            "epoch": epoch,
            "loss": epoch_loss,
        }
        torch.save(checkpoint, save_dir / f"mtcnet_epoch_{epoch:03d}.pt")
        torch.save(checkpoint, save_dir / "mtcnet_latest.pt")
        if is_best_loss:
            torch.save(checkpoint, save_dir / "mtcnet_best.pt")

        # ── Compute timing info (used in logging below) ─────────────────────
        elapsed_total = time.time() - train_start
        mins, secs = divmod(int(epoch_time), 60)
        total_h, _rem = divmod(int(elapsed_total), 3600)
        total_m, _ = divmod(_rem, 60)
        gpu_str = _gpu_mem_str(device)

        # ── Per-epoch DEV WER validation ───────────────────────────────────
        wer_tag = ""
        epoch_wer: float | None = None
        if val_loader is not None:
            log.info("  [VAL] Running validation ...")
            val_beam = getattr(args, "val_beam_width", 1)
            epoch_wer = run_epoch_val(model, val_loader, vocabulary, device, val_beam, log)
            is_best_wer = epoch_wer < best_wer
            if is_best_wer:
                best_wer = epoch_wer
                torch.save(checkpoint, save_dir / "mtcnet_best_wer.pt")
                wer_tag = "  *** BEST WER ***"

                # ── Write complete best-epoch snapshot to best_results.log ───────
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                gpu_alloc = torch.cuda.memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
                gpu_res   = torch.cuda.memory_reserved(device)   / 1024**3 if device.type == "cuda" else 0.0
                best_epoch_data = {
                    "timestamp":      ts,
                    "epoch":          epoch,
                    "total_epochs":   args.epochs,
                    "val_wer":        round(epoch_wer, 4),
                    "total_loss":     round(epoch_loss, 6),
                    "enc_loss":       round(epoch_enc,  6),
                    "align_loss":     round(epoch_align, 6),
                    "ling_loss":      round(epoch_ling,  6),
                    "lr":             lr,
                    "ling_weight":    ling_weight,
                    "epoch_time_s":   round(epoch_time, 1),
                    "total_time_s":   round(time.time() - train_start, 1),
                    "gpu_alloc_gb":   round(gpu_alloc, 3),
                    "gpu_reserved_gb": round(gpu_res, 3),
                    "checkpoint":     str((save_dir / "mtcnet_best_wer.pt").resolve()),
                    "vocab_size":     len(vocabulary),
                    "d_model":        config.d_model,
                    "transformer_layers": config.num_transformer_layers,
                    "num_decoder_layers": config.num_decoder_layers,
                    "dataset_size":   len(dataset),
                    "val_beam_width": val_beam,
                }
                sep = "=" * 72
                lines = [
                    sep,
                    f"[{ts}]  NEW BEST WER  —  Epoch {epoch:03d}/{args.epochs}",
                    sep,
                    f"  WER (val)          : {epoch_wer:.4f}%",
                    f"  Total loss         : {epoch_loss:.6f}",
                    f"  Encoding loss      : {epoch_enc:.6f}",
                    f"  Alignment loss     : {epoch_align:.6f}",
                    f"  Linguistic loss    : {epoch_ling:.6f}",
                    f"  Learning rate      : {lr:.2e}",
                    f"  Linguistic weight  : {ling_weight:.4f}",
                    f"  Epoch time         : {mins:02d}m {secs:02d}s",
                    f"  Total time         : {total_h:02d}h {total_m:02d}m",
                    f"  GPU mem alloc/res  : {gpu_alloc:.3f} / {gpu_res:.3f} GB",
                    f"  Checkpoint saved   : {best_epoch_data['checkpoint']}",
                    f"  Vocab size         : {len(vocabulary)}",
                    f"  Dataset size       : {len(dataset)}",
                    f"  d_model            : {config.d_model}",
                    f"  Transformer layers : {config.num_transformer_layers}",
                    f"  Decoder layers     : {config.num_decoder_layers}",
                    sep,
                    "",
                ]
                best_log_file.write("\n".join(lines) + "\n")

            log.info(
                f"  [VAL] Epoch {epoch:03d}  WER = {epoch_wer:.2f}%"
                f"  (best = {best_wer:.2f}%){wer_tag}"
            )
        else:
            is_best_wer = False

        best_loss_tag = "  *** NEW BEST LOSS ***" if is_best_loss else ""
        log.separator()
        log.info(
            f"EPOCH {epoch:03d}/{args.epochs} DONE "
            f"loss {epoch_loss:.4f} "
            f"enc {epoch_enc:.4f} "
            f"align {epoch_align:.4f} "
            f"ling {epoch_ling:.4f} "
            f"time {mins:02d}m{secs:02d}s "
            f"total {total_h:02d}h{total_m:02d}m"
            f"{gpu_str}"
            f"{best_loss_tag}"
        )
        log.separator()

        # ── Append row to epoch_history.csv ──────────────────────────────────
        gpu_alloc_gb = torch.cuda.memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        gpu_res_gb   = torch.cuda.memory_reserved(device)  / 1024**3 if device.type == "cuda" else 0.0
        history_row: dict[str, Any] = {
            "epoch":           epoch,
            "loss":            round(epoch_loss, 6),
            "enc_loss":        round(epoch_enc, 6),
            "align_loss":      round(epoch_align, 6),
            "ling_loss":       round(epoch_ling, 6),
            "val_wer":         round(epoch_wer, 4) if epoch_wer is not None else "",
            "is_best_wer":     int(is_best_wer),
            "epoch_time_s":    round(epoch_time, 1),
            "total_time_s":    round(elapsed_total, 1),
            "lr":              lr,
            "ling_weight":     round(ling_weight, 4),
            "gpu_mem_alloc_gb": round(gpu_alloc_gb, 3),
            "gpu_mem_reserved_gb": round(gpu_res_gb, 3),
        }
        history_writer.writerow(history_row)
        history_file.flush()

    history_file.close()

    # ── Final summary in best_results.log ─────────────────────────────────────
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_elapsed = time.time() - train_start
    th, rem = divmod(int(total_elapsed), 3600)
    tm, ts_s = divmod(rem, 60)
    summary_lines = [
        "=" * 72,
        f"[{ts}]  TRAINING COMPLETE  —  FINAL SUMMARY",
        "=" * 72,
        f"  Total epochs          : {args.epochs}",
        f"  Total training time   : {th:02d}h {tm:02d}m {ts_s:02d}s",
        f"  Best train loss       : {best_loss:.6f}",
    ]
    if val_loader is not None and best_epoch_data:
        summary_lines += [
            f"  Best val WER          : {best_wer:.4f}%",
            f"  Best WER epoch        : {best_epoch_data['epoch']:03d}",
            f"  Best epoch loss       : {best_epoch_data['total_loss']:.6f}",
            f"  Best epoch enc loss   : {best_epoch_data['enc_loss']:.6f}",
            f"  Best epoch align loss : {best_epoch_data['align_loss']:.6f}",
            f"  Best epoch ling loss  : {best_epoch_data['ling_loss']:.6f}",
            f"  Best epoch LR         : {best_epoch_data['lr']:.2e}",
            f"  Checkpoint path       : {best_epoch_data['checkpoint']}",
        ]
    summary_lines += [
        f"  Epoch history CSV     : {history_path.resolve()}",
        "=" * 72,
        "",
    ]
    best_log_file.write("\n".join(summary_lines) + "\n")
    best_log_file.close()

    log.separator("=")
    if val_loader is not None:
        log.info(f"Training complete. Best loss: {best_loss:.4f}  Best WER: {best_wer:.2f}%  Checkpoints: {save_dir.resolve()}")
    else:
        log.info(f"Training complete. Best loss: {best_loss:.4f}  Checkpoints: {save_dir.resolve()}")
    log.info(f"Epoch history saved  -> {history_path.resolve()}")
    if val_loader is not None:
        log.info(f"Best results saved   -> {best_log_path.resolve()}")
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
    parser.add_argument("--num-decoder-layers", type=int, default=1 if smoke_defaults else 2,
                        help="number of layers in the linguistic Transformer decoder (default: 2)")
    parser.add_argument("--linguistic-ctc-weight", type=float, default=1.0,
                        help="weight for the linguistic decoder CTC loss term (default: 1.0)")
    # Pretrained backbone — disabled for smoke test to avoid downloading weights.
    parser.add_argument(
        "--pretrained-backbone" if smoke_defaults else "--no-pretrained-backbone",
        dest="pretrained_backbone",
        action="store_true" if smoke_defaults else "store_false",
        default=False if smoke_defaults else True,
        help="disable ImageNet-pretrained ResNet18 backbone" if not smoke_defaults
             else "load ImageNet-pretrained ResNet18 weights",
    )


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
    train.add_argument("--lr", type=float, default=3e-5)
    train.add_argument("--warmup-start-lr", type=float, default=1e-6)
    train.add_argument("--min-lr", type=float, default=1e-7)
    train.add_argument("--warmup-epochs", type=int, default=3)
    train.add_argument("--cosine-epochs", type=int, default=70)
    train.add_argument("--weight-decay", type=float, default=1e-2)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--save-dir", default="checkpoints")
    train.add_argument("--log-every", type=int, default=10)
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
    train.add_argument("--persistent-workers", action="store_true", default=True,
                       help="keep DataLoader workers alive between epochs (default: True when num-workers>0)")
    train.add_argument("--no-persistent-workers", dest="persistent_workers", action="store_false",
                       help="disable persistent DataLoader workers")
    train.add_argument("--linguistic-warmup-epochs", type=int, default=3,
                       help="epochs to keep linguistic loss = 0 while backbone stabilises (default: 3)")
    train.add_argument("--linguistic-ramp-epochs", type=int, default=5,
                       help="epochs to linearly ramp linguistic weight from 0 to full (default: 5)")
    train.add_argument("--val-manifest", default=None, metavar="CSV",
                       help="dev/val CSV manifest for per-epoch WER evaluation (optional)")
    train.add_argument("--val-beam-width", type=int, default=5,
                       help="beam width for validation decoding (1=greedy, 5=recommended; default: 5)")
    train.add_argument("--val-batch-size", type=int, default=4,
                       help="batch size for validation (can differ from training; default: 4)")
    # ── Regularisation & fine-tuning ────────────────────────────────────────
    train.add_argument("--label-smoothing", type=float, default=0.0,
                       help="CTC confidence penalty weight (0.0=off, 0.1=recommended; default: 0.0)")
    train.add_argument("--grad-accum-steps", type=int, default=1,
                       help="gradient accumulation steps (effective_batch = batch_size * accum; default: 1)")
    train.add_argument("--cosine-restart", action="store_true",
                       help="reset cosine LR schedule from resume epoch (fresh warmup + decay cycle)")
    train.add_argument("--temporal-mask-p", type=float, default=0.0,
                       help="probability of applying temporal frame masking augmentation (0.0=off, 0.3=recommended)")
    train.add_argument("--temporal-mask-max-len", type=int, default=10,
                       help="max contiguous frames to mask in temporal masking (default: 10)")
    train.add_argument("--random-erasing-p", type=float, default=0.0,
                       help="per-frame probability of random rectangle erasing (0.0=off, 0.3=recommended)")
    train.add_argument("--temporal-scale-min", type=float, default=0.8,
                       help="minimum temporal scale factor for augmentation (default: 0.8)")
    train.add_argument("--temporal-scale-max", type=float, default=1.2,
                       help="maximum temporal scale factor for augmentation (default: 1.2)")
    train.add_argument("--visual-encoding-weight", type=float, default=1.0,
                       help="weight for the visual encoding (pre-Transformer) CTC loss (default: 1.0)")
    train.add_argument("--visual-alignment-weight", type=float, default=1.0,
                       help="weight for the visual alignment (post-Transformer) CTC loss (default: 1.0, VAC paper uses 5-25)")
    train.add_argument("--drop-path-rate", type=float, default=0.1,
                       help="stochastic depth max drop rate for Transformer layers (default: 0.1)")
    train.add_argument("--feature-dropout", type=float, default=0.1,
                       help="dropout applied to features after backbone projection (default: 0.1)")
    # ── V3 architectural improvements ───────────────────────────────────────
    train.add_argument("--use-spatial-attention", action="store_true", default=True,
                        help="use learnable spatial attention pooling instead of mean pooling (default: on)")
    train.add_argument("--no-spatial-attention", dest="use_spatial_attention", action="store_false",
                        help="disable spatial attention pooling (use legacy mean pooling)")
    train.add_argument("--temporal-stride", type=int, default=2,
                        help="temporal downsampling stride before Transformer (1=no stride, 2=halve; default: 2)")
    train.add_argument("--multi-scale-kernels", type=int, nargs="+", default=[3, 5, 7],
                        help="kernel sizes for multi-scale temporal convolution (default: 3 5 7)")
    train.add_argument("--freeze-backbone-epochs", type=int, default=0,
                        help="freeze ResNet backbone for first N epochs (0=never freeze; default: 0)")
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
