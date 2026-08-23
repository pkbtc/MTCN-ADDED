#!/bin/bash
# ══════════════════════════════════════════════════════════════════════
# MTCNet Fine-Tuning Script — Resume from best WER checkpoint with
# all anti-overfitting fixes applied.
#
# Changes from the original training run:
#   1. Gradient accumulation (4 steps → effective batch_size=8)
#   2. Label smoothing (CTC confidence penalty, weight=0.1)
#   3. Temporal masking (SpecAugment-style, p=0.3, max_len=10)
#   4. Cosine warm restart (fresh LR schedule from resume point)
#   5. Higher LR (1e-4 peak → enables the model to escape the plateau)
#   6. Beam search validation (beam=5 for accurate WER reporting)
#   7. 30-epoch fine-tuning cycle (cosine decay over 28 ep + 2 warmup)
# ══════════════════════════════════════════════════════════════════════

set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJ_DIR"

# Activate the conda environment with compatible CUDA (PyTorch 2.1.2+cu121)
eval "$(conda shell.bash hook)"
conda activate sen_cslr

python main.py train \
    --manifest          data/train.csv \
    --vocab             data/vocab.txt \
    --val-manifest      data/dev.csv \
    --resume            checkpoints/mtcnet_full/mtcnet_best_wer.pt \
    --save-dir          checkpoints/mtcnet_finetune \
    --log-file          logs/mtcnet_finetune.log \
    --device            cuda \
    --epochs            80 \
    --batch-size        2 \
    --num-workers       4 \
    \
    `# === Anti-overfitting fixes ===` \
    --grad-accum-steps  4 \
    --label-smoothing   0.1 \
    --temporal-mask-p   0.3 \
    --temporal-mask-max-len 10 \
    \
    `# === LR schedule: fresh 30-epoch cosine cycle ===` \
    --lr                1e-4 \
    --warmup-start-lr   1e-6 \
    --min-lr            1e-7 \
    --warmup-epochs     2 \
    --cosine-epochs     28 \
    --cosine-restart \
    \
    `# === Validation ===` \
    --val-beam-width    5 \
    --val-batch-size    4 \
    \
    `# === Existing flags ===` \
    --amp \
    --gradient-checkpointing \
    --grad-clip         1.0 \
    --weight-decay      1e-2 \
    --dropout           0.1 \
    --log-every         10
