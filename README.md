# Motion-Temporal Calibration Network (MTCNet)

This is a runnable PyTorch implementation of the supplied MTCNet paper for
continuous sign language recognition. It includes:

- Cross-Frame Motion Refinement (CFMR)
- Temporal-Channel Adaptive Recalibration (TCAR)
- ResNet18 visual backbone
- short-term temporal 1D CNN
- Transformer temporal encoder
- CTC loss, greedy decoding, and beam-search decoding
- generic video/folder manifest training and inference utilities

## Quick Check

Run a full forward/backward/CTC decode pass with synthetic data:

```powershell
python main.py smoke-test
```

With no arguments, `python main.py` also runs the smoke test.

## Data Format

Create a vocabulary file with one gloss per line. CTC blank is index `0`; the
first line in the vocabulary becomes class `1`.

```text
HELLO
WEATHER
RAIN
```

Create a CSV, TSV, or JSONL manifest. Supported media columns are `video`,
`path`, or `frames`. Supported label columns are `gloss`, `glosses`, `label`, or
`text`.

```csv
video,gloss
videos/sample_001.mp4,HELLO WEATHER
frames/sample_002,RAIN WEATHER
```

Media paths may point to a video file or a directory of ordered frame images.

## Train

```powershell
python main.py train `
  --manifest data/train.csv `
  --vocab data/vocab.txt `
  --root data `
  --batch-size 2 `
  --epochs 80 `
  --device auto
```

The training defaults follow the paper where practical: 256 resize, 224 crop,
random horizontal flip, temporal scaling augmentation, AdamW, 3 warm-up epochs,
50 cosine epochs, and 80 total epochs. The paper cites VAC-style Visual
Encoding and Visual Alignment losses with weights `1.0` and `25.0`; this
implementation provides that as an auxiliary CTC head before the Transformer and
a final CTC head after the Transformer.

## Infer

```powershell
python main.py infer `
  --input data/videos/sample.mp4 `
  --vocab data/vocab.txt `
  --checkpoint checkpoints/mtcnet_latest.pt `
  --beam-width 3
```

Without a checkpoint, inference still runs but predictions come from random
weights and are only useful for pipeline testing.

## Notes

The original paper reports dataset-specific performance on PHOENIX-2014,
PHOENIX-2014-T, and CSL. This repository implements the model and training
pipeline, but reproducing those numbers requires the corresponding datasets,
official splits, and enough GPU training time.

The paper lists `d_model = 786`, but that value is not divisible by the stated
multi-head attention setup. This implementation uses the standard Transformer
width `768` by default.
