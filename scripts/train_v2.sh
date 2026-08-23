#!/bin/bash
# ══════════════════════════════════════════════════════════════════════
# MTCNet V2 Training — Full 80-epoch run with all improvements.
# Target: WER < 25% on PHOENIX-2014 dev set.
#
# Key improvements over the original training:
#   1. Gradient accumulation 4x → effective batch_size = 8
#   2. Label smoothing 0.15 (CTC confidence penalty)
#   3. Temporal masking (SpecAugment-style, p=0.5)
#   4. Random erasing (CutOut-style, p=0.3)
#   5. Wider temporal scale (0.7–1.3 vs 0.8–1.2)
#   6. DropPath / stochastic depth (rate=0.15)
#   7. Feature dropout (0.15 after backbone)
#   8. Visual alignment weight = 5.0 (VAC-style emphasis)
#   9. Higher LR (1e-4) with proper cosine schedule
#  10. Beam-5 validation for accurate WER tracking
#  11. Higher dropout (0.15 vs 0.1)
# ══════════════════════════════════════════════════════════════════════

set -eo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJ_DIR"

# Activate the conda environment with compatible CUDA
eval "$(conda shell.bash hook)"
conda activate sen_cslr

python main.py train \
    --manifest          data/train.csv \
    --vocab             data/vocab.txt \
    --val-manifest      data/dev.csv \
    --save-dir          checkpoints/mtcnet_v2 \
    --log-file          logs/mtcnet_v2_train.log \
    --device            cuda \
    --epochs            80 \
    --batch-size        2 \
    --num-workers       3 \
    \
    `# === LR schedule ===` \
    --lr                1e-4 \
    --warmup-start-lr   1e-6 \
    --min-lr            1e-7 \
    --warmup-epochs     5 \
    --cosine-epochs     75 \
    \
    `# === Gradient accumulation (effective batch=8) ===` \
    --grad-accum-steps  4 \
    \
    `# === Regularisation ===` \
    --label-smoothing   0.15 \
    --dropout           0.15 \
    --drop-path-rate    0.15 \
    --feature-dropout   0.15 \
    --weight-decay      5e-2 \
    --grad-clip         1.0 \
    \
    `# === Data augmentation ===` \
    --temporal-mask-p       0.5 \
    --temporal-mask-max-len 12 \
    --random-erasing-p      0.3 \
    --temporal-scale-min    0.7 \
    --temporal-scale-max    1.3 \
    \
    `# === Loss weights (VAC-style) ===` \
    --visual-encoding-weight  1.0 \
    --visual-alignment-weight 5.0 \
    \
    `# === Validation ===` \
    --val-beam-width    5 \
    --val-batch-size    4 \
    \
    `# === VRAM optimisation ===` \
    --amp \
    --gradient-checkpointing \
    --log-every         10
