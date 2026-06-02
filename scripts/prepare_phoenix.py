"""
prepare_phoenix.py
------------------
Converts PHOENIX-2014 annotation CSVs into MTCNet-compatible manifests.

Usage:
    python scripts/prepare_phoenix.py --phoenix-root "C:/path/to/PHOENIX-2014"

The PHOENIX-2014 dataset directory should contain:
    phoenix2014-release/
      phoenix-2014-multisigner/
        annotations/manual/   <- train/dev/test.corpus.csv
        features/fullFrame-210x260px/  <- frame image folders
"""

import argparse
import csv
import pathlib
import sys


ANNO_SUBPATH   = "phoenix2014-release/phoenix-2014-multisigner/annotations/manual"
FRAMES_SUBPATH = "phoenix2014-release/phoenix-2014-multisigner/features/fullFrame-210x260px"


def convert_split(phoenix_root: pathlib.Path, split: str, out_dir: pathlib.Path) -> int:
    anno_path   = phoenix_root / ANNO_SUBPATH / f"{split}.corpus.csv"
    frames_base = phoenix_root / FRAMES_SUBPATH / split
    out_path    = out_dir / f"{split}.csv"

    if not anno_path.exists():
        print(f"[ERROR] Annotation file not found: {anno_path}")
        sys.exit(1)

    written = 0
    skipped = 0

    with open(anno_path, encoding="utf-8") as fin, \
         open(out_path, "w", newline="", encoding="utf-8") as fout:

        reader = csv.DictReader(fin, delimiter="|")
        writer = csv.writer(fout)
        writer.writerow(["video", "gloss"])

        for row in reader:
            # Actual PHOENIX CSV columns: id|folder|signer|annotation
            # 'id' is just the clip name, 'signer' is a separate column.
            clip_name = row["id"].strip()
            signer    = row.get("signer", "").strip()
            gloss     = row.get("annotation", "").strip()

            if not clip_name or not signer or not gloss:
                skipped += 1
                continue

            # Actual layout: features/fullFrame-210x260px/<split>/<clip_name>/1/*.png
            frame_dir = frames_base / clip_name / "1"

            if not frame_dir.exists():
                skipped += 1
                continue

            # Store as a relative path from the data/ directory so the manifest
            # is portable. main.py resolves relative paths against --root.
            rel_path = frame_dir.as_posix()
            writer.writerow([rel_path, gloss])
            written += 1

    print(f"[{split:5s}]  {written:6d} rows written  ({skipped} skipped)  -> {out_path}")
    return written


def build_vocab(train_csv: pathlib.Path, vocab_path: pathlib.Path) -> int:
    import collections
    counts: collections.Counter = collections.Counter()

    with open(train_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for gloss in row["gloss"].strip().split():
                counts[gloss] += 1

    with open(vocab_path, "w", encoding="utf-8") as f:
        for gloss, _ in counts.most_common():
            f.write(gloss + "\n")

    print(f"[vocab]  {len(counts)} unique glosses  -> {vocab_path}")
    return len(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PHOENIX-2014 for MTCNet training")
    parser.add_argument(
        "--phoenix-root",
        required=True,
        help="Root directory of the PHOENIX-2014 dataset (contains phoenix2014-release/)",
    )
    parser.add_argument(
        "--out-dir",
        default="data",
        help="Output directory for manifests and vocab (default: data/)",
    )
    args = parser.parse_args()

    phoenix_root = pathlib.Path(args.phoenix_root).expanduser().resolve()
    out_dir      = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not phoenix_root.exists():
        print(f"[ERROR] PHOENIX root not found: {phoenix_root}")
        sys.exit(1)

    print(f"PHOENIX root : {phoenix_root}")
    print(f"Output dir   : {out_dir.resolve()}\n")

    for split in ("train", "dev", "test"):
        convert_split(phoenix_root, split, out_dir)

    train_csv  = out_dir / "train.csv"
    vocab_path = out_dir / "vocab.txt"
    build_vocab(train_csv, vocab_path)

    print("\nDone! Next step:")
    print(f"  python main.py train --manifest {train_csv} --vocab {vocab_path} --device auto")


if __name__ == "__main__":
    main()
