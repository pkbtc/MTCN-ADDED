"""
eval_wer.py - Word Error Rate evaluation for MTCNet across epoch checkpoints.

Usage:
    python eval_wer.py \
        --manifest  data/test.csv \
        --vocab     data/vocab.txt \
        --root      d:/dataset \
        --ckpt-dir  checkpoints \
        --epochs    80 \
        [--batch-size 4] \
        [--beam-width 3] \
        [--device auto] \
        [--log-file  logs/eval_wer.log] \
        [--output    logs/wer_history.csv]

WER formula (NIST):
    WER = (S + D + I) / N
where N = total reference words, S = substitutions, D = deletions, I = insertions.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

# Reduce CUDA allocator fragmentation (same as main.py)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mtcnet.data import (
    SignVideoDataset,
    collate_sign_videos,
    read_vocabulary,
)
from mtcnet.decoding import ids_to_tokens, beam_search_decode, beam_search_decode_lm, greedy_decode
from mtcnet.lm import NgramLM
from mtcnet.model import MTCNet, MTCNetConfig


# ---------------------------------------------------------------------------
# Logger  (mirrors main.py)
# ---------------------------------------------------------------------------

class Logger:
    """Writes timestamped log lines to stdout and optionally a log file."""

    def __init__(self, log_file: str | Path | None = None) -> None:
        self._file: TextIO | None = None
        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(log_path, "w", encoding="utf-8", buffering=1)
            self.info(f"Log file : {log_path.resolve()}")

    def _ts(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def info(self, msg: str) -> None:
        line = f"[{self._ts()}] {msg}"
        print(line, flush=True)
        if self._file is not None:
            self._file.write(line + "\n")

    def separator(self, char: str = "-", width: int = 72) -> None:
        self.info(char * width)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


# ---------------------------------------------------------------------------
# WER helpers
# ---------------------------------------------------------------------------

def _edit_distance(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) via dynamic programming."""
    n, m = len(ref), len(hyp)
    INF = 10**9
    cost = [[(INF, INF, INF)] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = (0, 0, 0)
    for i in range(1, n + 1):
        cost[i][0] = (0, i, 0)
    for j in range(1, m + 1):
        cost[0][j] = (0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s, d, ins = cost[i - 1][j - 1]
            if ref[i - 1] == hyp[j - 1]:
                match = (s, d, ins)
            else:
                match = (s + 1, d, ins)

            s2, d2, ins2 = cost[i - 1][j]
            delete = (s2, d2 + 1, ins2)

            s3, d3, ins3 = cost[i][j - 1]
            insert = (s3, d3, ins3 + 1)

            def total(t: tuple[int, int, int]) -> int:
                return t[0] + t[1] + t[2]

            best = min(match, delete, insert, key=total)
            cost[i][j] = best

    return cost[n][m]


def compute_wer(
    references: list[list[str]],
    hypotheses: list[list[str]],
) -> dict[str, float]:
    """Compute corpus-level WER."""
    total_S = total_D = total_I = total_N = 0
    for ref, hyp in zip(references, hypotheses):
        S, D, I = _edit_distance(ref, hyp)
        total_S += S
        total_D += D
        total_I += I
        total_N += len(ref)
    N = max(1, total_N)
    wer = (total_S + total_D + total_I) / N * 100.0
    return {
        "WER": round(wer, 4),
        "S": total_S,
        "D": total_D,
        "I": total_I,
        "N": total_N,
        "errors": total_S + total_D + total_I,
    }


# ---------------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------------

def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# ---------------------------------------------------------------------------
# Per-checkpoint evaluation
# ---------------------------------------------------------------------------

def evaluate_checkpoint(
    checkpoint_path: Path,
    test_loader: DataLoader,
    vocabulary: list[str],
    device: torch.device,
    beam_width: int,
    log: Logger,
    log_every: int = 10,
    cache_clear_every: int = 20,
    use_linguistic: bool = True,
    ensemble_alpha: float = 0.5,
    lm: NgramLM | None = None,
    lm_weight: float = 0.5,
    word_bonus: float = 0.0,
) -> dict[str, float]:
    """Load checkpoint, run decoding on the full test set, return WER stats.

    Args:
        use_linguistic: If True, blend visual + linguistic log-probs before
            decoding (uses your novelty). Set False for visual-only ablation.
        ensemble_alpha: Weight given to the visual head (0.0–1.0).
            Linguistic head gets (1 - ensemble_alpha). Default 0.5 = equal blend.
        lm: Optional NgramLM for shallow fusion. If None, uses standard beam search.
        lm_weight: LM weight lambda for shallow fusion (default 0.5).
        word_bonus: Insertion bonus per token (default 0.0).
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = MTCNetConfig.from_dict(checkpoint["config"])
    model = MTCNet(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    all_refs: list[list[str]] = []
    all_hyps: list[list[str]] = []
    total_samples = len(test_loader.dataset)  # type: ignore[arg-type]
    seen = 0
    t0 = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader, start=1):
            videos = batch["videos"].to(device, non_blocking=True)
            video_lengths = batch["video_lengths"].to(device, non_blocking=True)

            try:
                if use_linguistic:
                    # ✅ Use linguistic ensemble — blends visual + linguistic heads
                    logits, output_lengths, ling_logits = model(
                        videos, video_lengths, return_linguistic=True
                    )
                    logits = (
                        ensemble_alpha * F.log_softmax(logits.cpu(), dim=-1)
                        + (1.0 - ensemble_alpha) * F.log_softmax(ling_logits.cpu(), dim=-1)
                    )
                    output_lengths = output_lengths.cpu()
                    del ling_logits
                else:
                    # Visual-only (ablation mode)
                    logits, output_lengths = model(videos, video_lengths)
                    logits = logits.cpu()
                    output_lengths = output_lengths.cpu()
            except torch.cuda.OutOfMemoryError:
                log.info(
                    f"    [OOM] batch {batch_idx} skipped -- reduce --batch-size or add --max-frames"
                )
                del videos, video_lengths
                torch.cuda.empty_cache()
                continue

            # Move logits to CPU — already done above during ensemble fusion
            batch_n = videos.shape[0]
            del videos, video_lengths

            if beam_width > 1:
                if lm is not None:
                    # ✅ Shallow LM fusion beam search
                    pred_ids = beam_search_decode_lm(
                        logits, output_lengths,
                        vocabulary=vocabulary,
                        lm=lm,
                        lm_weight=lm_weight,
                        word_bonus=word_bonus,
                        beam_width=beam_width,
                    )
                else:
                    pred_ids = beam_search_decode(logits, output_lengths, beam_width=beam_width)
            else:
                pred_ids = greedy_decode(logits, output_lengths)

            del logits, output_lengths

            hyp_tokens = ids_to_tokens(pred_ids, vocabulary)

            target_ids = batch["targets"]
            target_lengths = batch["target_lengths"]
            offset = 0
            for length in target_lengths.tolist():
                ids = target_ids[offset : offset + int(length)].tolist()
                ref_tokens = [
                    vocabulary[tid - 1] if 0 < tid <= len(vocabulary) else f"<{tid}>"
                    for tid in ids
                ]
                all_refs.append(ref_tokens)
                offset += int(length)

            all_hyps.extend(hyp_tokens)
            seen += batch_n

            # Periodically flush CUDA cache to prevent fragmentation OOM
            if device.type == "cuda" and batch_idx % cache_clear_every == 0:
                torch.cuda.empty_cache()

            if batch_idx % log_every == 0 or seen == total_samples:
                elapsed = time.time() - t0
                sps = seen / max(elapsed, 1e-6)
                running = compute_wer(all_refs, all_hyps)
                log.info(
                    f"    batch {batch_idx:>4} | sample {seen:>4}/{total_samples}"
                    f"  running WER {running['WER']:>7.2f}%"
                    f"  {sps:.2f} samp/s"
                )

    # Explicitly free model weights from GPU VRAM before returning
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return compute_wer(all_refs, all_hyps)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Word Error Rate for MTCNet across epoch checkpoints"
    )
    parser.add_argument("--manifest",    required=True,  help="Path to test CSV/TSV/JSONL manifest")
    parser.add_argument("--root",        default=None,   help="Root dir for relative media paths (default: manifest parent)")
    parser.add_argument("--vocab",       required=True,  help="Path to vocab.txt")
    parser.add_argument("--ckpt-dir",    default="checkpoints", help="Directory with epoch checkpoints")
    parser.add_argument("--epochs",      type=int, default=10,  help="Number of epochs to evaluate")
    parser.add_argument("--batch-size",  type=int, default=4)
    parser.add_argument("--beam-width",  type=int, default=3,   help="CTC beam width (1 = greedy)")
    parser.add_argument("--device",      default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-frames",  type=int, default=None)
    parser.add_argument("--resize-size", type=int, default=256)
    parser.add_argument("--crop-size",   type=int, default=224)
    parser.add_argument("--log-every",   type=int, default=10,  help="Log running WER every N batches")
    parser.add_argument("--log-file",    default="logs/eval_wer.log",
                        help="Path to write evaluation log (default: logs/eval_wer.log)")
    parser.add_argument("--output",      default="logs/wer_history.csv",
                        help="CSV file to save per-epoch WER results")
    parser.add_argument("--use-linguistic", action="store_true", default=True,
                        help="Blend visual + linguistic log-probs at decode time (default: True)")
    parser.add_argument("--no-linguistic", dest="use_linguistic", action="store_false",
                        help="Disable linguistic decoder — visual-only decoding (ablation)")
    parser.add_argument("--ensemble-alpha", type=float, default=0.5,
                        help="Weight for visual head in ensemble (0–1). Linguistic gets 1-alpha. Default: 0.5")
    parser.add_argument("--lm", default=None, metavar="JSON",
                        help="Path to NgramLM JSON file built by scripts/build_lm.py (optional)")
    parser.add_argument("--lm-weight", type=float, default=0.5,
                        help="LM shallow fusion weight lambda (default: 0.5)")
    parser.add_argument("--word-bonus", type=float, default=0.0,
                        help="Insertion bonus per token to counteract blank bias (default: 0.0)")
    args = parser.parse_args()

    log = Logger(args.log_file)

    log.separator("=")
    log.info("MTCNet WER Evaluation")
    log.separator("=")
    device = _device(args.device)
    log.info(f"Device     : {device}")
    if device.type == "cuda":
        log.info(f"GPU        : {torch.cuda.get_device_name(device)}")
    log.info(f"Manifest   : {args.manifest}")
    log.info(f"Root       : {args.root or '(manifest parent)'}")
    log.info(f"Vocab      : {args.vocab}")
    log.info(f"Ckpt dir   : {args.ckpt_dir}")
    log.info(f"Epochs     : 1 - {args.epochs}")
    log.info(f"Batch size : {args.batch_size}")
    log.info(f"Beam width : {args.beam_width}")
    log.info(f"Resize/Crop: {args.resize_size} / {args.crop_size}")
    log.info(f"Output CSV : {args.output}")
    log.info(f"Linguistic : {'enabled (ensemble alpha=' + str(args.ensemble_alpha) + ')' if args.use_linguistic else 'DISABLED (visual-only ablation)'}")
    if args.lm:
        log.info(f"LM path    : {args.lm}")
        log.info(f"LM weight  : {args.lm_weight}")
        log.info(f"Word bonus : {args.word_bonus}")
    log.separator()

    vocabulary = read_vocabulary(args.vocab)
    log.info(f"Vocab size : {len(vocabulary)}")

    # ── Load language model (optional) ────────────────────────────────────
    lm: NgramLM | None = None
    if args.lm:
        lm = NgramLM.load(args.lm)
        log.info(f"LM loaded  : order={lm.order}, vocab={lm.vocab_size}")
    log.separator()

    dataset = SignVideoDataset(
        args.manifest,
        vocabulary,
        train=False,
        root=args.root,
        max_frames=args.max_frames,
        resize_size=args.resize_size,
        crop_size=args.crop_size,
        filter_oov=True,
    )
    if dataset.skipped_oov > 0:
        total_rows = len(dataset) + dataset.skipped_oov
        log.info(
            f"[WARNING] Skipped {dataset.skipped_oov}/{total_rows} samples "
            f"with out-of-vocabulary glosses."
        )
    log.info(f"Eval set   : {len(dataset)} samples")
    log.separator()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_sign_videos,
        pin_memory=device.type == "cuda",
    )


    ckpt_dir = Path(args.ckpt_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Table header
    header = f"{'Epoch':>6}  {'WER (%)':>9}  {'Sub':>6}  {'Del':>6}  {'Ins':>6}  {'Errors':>7}  {'Ref words':>9}  {'Time (s)':>8}"
    divider = "-" * len(header)
    log.info(divider)
    log.info(header)
    log.info(divider)

    results: list[dict] = []
    eval_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ckpt_name = f"mtcnet_epoch_{epoch:03d}.pt"
        ckpt_path = ckpt_dir / ckpt_name

        if not ckpt_path.exists():
            log.info(f"  Epoch {epoch:03d}: checkpoint not found -- {ckpt_path}")
            continue

        log.info(f"  Epoch {epoch:03d} | {ckpt_name} | starting ...")
        ep_t0 = time.time()
        stats = evaluate_checkpoint(
            ckpt_path, loader, vocabulary, device, args.beam_width,
            log=log, log_every=args.log_every,
            use_linguistic=args.use_linguistic,
            ensemble_alpha=args.ensemble_alpha,
            lm=lm,
            lm_weight=args.lm_weight,
            word_bonus=args.word_bonus,
        )
        ep_secs = time.time() - ep_t0

        row = {
            "epoch":     epoch,
            "wer":       stats["WER"],
            "sub":       stats["S"],
            "del":       stats["D"],
            "ins":       stats["I"],
            "errors":    stats["errors"],
            "ref_words": stats["N"],
            "time_s":    round(ep_secs, 1),
        }
        results.append(row)

        log.info(
            f"  {epoch:>6}  {stats['WER']:>9.4f}  {stats['S']:>6}  "
            f"{stats['D']:>6}  {stats['I']:>6}  {stats['errors']:>7}  "
            f"{stats['N']:>9}  {ep_secs:>8.1f}s"
        )

    log.info(divider)

    total_elapsed = time.time() - eval_start
    th, rem = divmod(int(total_elapsed), 3600)
    tm, ts = divmod(rem, 60)
    log.info(f"Total evaluation time: {th:02d}h {tm:02d}m {ts:02d}s")

    if results:
        best = min(results, key=lambda r: r["wer"])
        log.separator("=")
        log.info(f"[BEST] WER: {best['wer']:.4f}%  at epoch {best['epoch']:03d}")
        log.info(f"       Errors: {best['errors']} / {best['ref_words']} reference words")
        log.separator("=")

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["epoch", "wer", "sub", "del", "ins", "errors", "ref_words", "time_s"],
        )
        writer.writeheader()
        writer.writerows(results)
    log.info(f"Results saved -> {output_path.resolve()}")
    log.close()


if __name__ == "__main__":
    main()
