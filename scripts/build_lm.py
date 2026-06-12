"""
build_lm.py — Build an N-gram Language Model from a training manifest.

Reads gloss sequences from a CSV/TSV/JSONL manifest and trains an NgramLM.
The resulting model is saved as a JSON file for use during evaluation.

Usage
-----
    python scripts/build_lm.py \
        --manifest  data/train.csv \
        --vocab     data/vocab.txt \
        --output    data/lm_trigram.json \
        [--order    3] \
        [--alpha    1.0]

Then use during evaluation:
    python eval_wer.py ... \
        --lm        data/lm_trigram.json \
        --lm-weight 0.5 \
        --word-bonus 0.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mtcnet.data import _read_manifest, read_vocabulary
from mtcnet.lm import NgramLM


def extract_sequences(manifest_path: str, vocab_set: set[str]) -> list[list[str]]:
    """Read gloss sequences from a manifest file.

    Args:
        manifest_path: Path to CSV/TSV/JSONL manifest.
        vocab_set: Set of known gloss tokens (for OOV filtering).

    Returns:
        List of gloss sequences (each a list of strings).
    """
    rows = _read_manifest(Path(manifest_path))
    sequences: list[list[str]] = []
    skipped_oov = 0
    skipped_empty = 0

    label_keys = ("gloss", "glosses", "label", "text")

    for row in rows:
        label: str | None = None
        for key in label_keys:
            val = row.get(key)
            if val:
                label = str(val).strip()
                break

        if not label:
            skipped_empty += 1
            continue

        tokens = label.split()
        # Skip sequences with OOV tokens so the LM vocab stays clean.
        if not all(t in vocab_set for t in tokens):
            skipped_oov += 1
            continue

        sequences.append(tokens)

    print(f"[build_lm] Loaded {len(sequences)} sequences "
          f"(skipped {skipped_oov} OOV, {skipped_empty} empty).")
    return sequences


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an N-gram Language Model from a training manifest"
    )
    parser.add_argument("--manifest", required=True,
                        help="Path to training CSV/TSV/JSONL manifest")
    parser.add_argument("--vocab", required=True,
                        help="Path to vocabulary file (one gloss per line)")
    parser.add_argument("--output", required=True,
                        help="Output path for saved LM JSON file")
    parser.add_argument("--order", type=int, default=3,
                        help="N-gram order (1=unigram, 2=bigram, 3=trigram). Default: 3")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Laplace smoothing parameter. Default: 1.0")
    args = parser.parse_args()

    print(f"[build_lm] Reading vocabulary: {args.vocab}")
    vocabulary = read_vocabulary(args.vocab)
    vocab_set = set(vocabulary)
    print(f"[build_lm] Vocabulary size: {len(vocabulary)}")

    print(f"[build_lm] Reading manifest: {args.manifest}")
    sequences = extract_sequences(args.manifest, vocab_set)

    if not sequences:
        print("[build_lm] ERROR: No valid sequences found. Check manifest format.", file=sys.stderr)
        sys.exit(1)

    print(f"[build_lm] Training {args.order}-gram LM (alpha={args.alpha}) ...")
    lm = NgramLM(order=args.order, alpha=args.alpha)
    lm.train(sequences)

    print(f"[build_lm] LM stats:")
    print(f"  Order         : {lm.order}")
    print(f"  Vocab size    : {lm.vocab_size}")
    print(f"  Sequences     : {lm._num_sequences}")

    lm.save(args.output)
    print(f"[build_lm] Done. LM saved -> {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
