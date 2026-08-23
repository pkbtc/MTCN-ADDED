#!/bin/bash
# ══════════════════════════════════════════════════════════════════════
# MTCNet V3 Training — Architectural fixes targeting WER < 30%.
#
# Changes from V2 (which plateaued at ~40% WER):
#   1. Spatial attention pooling (replaces mean pooling)
#      → preserves hand shape & position information
#   2. Temporal stride=2 before Transformer
#      → reduces CTC frame:label ratio from 15:1 to ~7:1
#   3. Multi-scale temporal convolution (kernels 3,5,7)
#      → captures motion at multiple speeds
#   4. Backbone frozen for first 5 epochs
#      → prevents early co-adaptation, reduces effective params
#   5. Shorter cosine schedule (50 epochs, not 75)
#      → reaches low LR sooner for fine-grained convergence
#   6. All V2 regularisation preserved (label smooth, droppath, etc.)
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
    --save-dir          checkpoints/mtcnet_v3 \
    --log-file          logs/mtcnet_v3_train.log \
    --device            cuda \
    --epochs            80 \
    --batch-size        2 \
    --num-workers       3 \
    \
    `# === LR schedule (shorter cosine for faster convergence) ===` \
    --lr                1e-4 \
    --warmup-start-lr   1e-6 \
    --min-lr            1e-7 \
    --warmup-epochs     5 \
    --cosine-epochs     50 \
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
    `# === V3 architectural improvements ===` \
    --use-spatial-attention \
    --temporal-stride       2 \
    --multi-scale-kernels   3 5 7 \
    --freeze-backbone-epochs 5 \
    \
    `# === Validation ===` \
    --val-beam-width    5 \
    --val-batch-size    4 \
    \
    `# === VRAM optimisation ===` \
    --amp \
    --gradient-checkpointing \
    --log-every         10
