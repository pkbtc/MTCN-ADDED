"""Pre-process PNG frame directories into single .npy files for fast loading.

Each video directory (e.g., .../train/video_name/1/) containing N PNG frames
gets saved as a single .npy file:  <output_root>/train/video_name/1.npy
with shape [N, H, W, 3] uint8.

This converts ~200 individual PNG reads per sample into ONE numpy array load,
which is ~10-20x faster for data loading.

Usage:
    python scripts/preprocess_frames.py \
        --input "/media/pranjal/New Volume/dataset/phoenix2014-release/phoenix-2014-multisigner/features/fullFrame-210x260px" \
        --output "/media/pranjal/New Volume/dataset/phoenix2014-release/phoenix-2014-multisigner/features/npy-210x260px" \
        --resize 224
"""

import argparse
import sys
from pathlib import Path
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np


def find_video_dirs(root: Path):
    """Find all leaf directories containing PNG images."""
    video_dirs = []
    for split in ["train", "dev", "test"]:
        split_dir = root / split
        if not split_dir.exists():
            continue
        for video_dir in sorted(split_dir.iterdir()):
            if not video_dir.is_dir():
                continue
            # Could be video_dir itself or video_dir/1/
            for sub in sorted(video_dir.rglob("*.png")):
                leaf = sub.parent
                if leaf not in video_dirs:
                    video_dirs.append(leaf)
    return video_dirs


def process_video(args):
    """Convert a directory of PNGs to a single .npy file."""
    src_dir, output_root, input_root, resize = args

    # Get relative path from input root
    rel = src_dir.relative_to(input_root)
    out_path = output_root / rel.with_suffix(".npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        return f"SKIP {rel}"

    # Read all PNGs sorted by name
    png_files = sorted(src_dir.glob("*.png"), key=lambda p: p.name)
    if not png_files:
        return f"EMPTY {rel}"

    frames = []
    for png in png_files:
        img = cv2.imread(str(png), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if resize:
            img = cv2.resize(img, (resize, resize), interpolation=cv2.INTER_LINEAR)
        frames.append(img)

    if not frames:
        return f"EMPTY {rel}"

    arr = np.stack(frames, axis=0)  # [N, H, W, 3]
    np.save(str(out_path), arr)
    return f"OK {rel} ({len(frames)} frames)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Root of fullFrame-210x260px/")
    parser.add_argument("--output", required=True, help="Output root for .npy files")
    parser.add_argument("--resize", type=int, default=None,
                        help="Resize frames to this square size (e.g., 224)")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    input_root = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    workers = args.workers or min(cpu_count(), 8)

    print(f"Input:   {input_root}")
    print(f"Output:  {output_root}")
    print(f"Resize:  {args.resize or 'None (keep original)'}")
    print(f"Workers: {workers}")

    video_dirs = find_video_dirs(input_root)
    print(f"Found {len(video_dirs)} video directories")

    tasks = [(d, output_root, input_root, args.resize) for d in video_dirs]

    done = 0
    with Pool(workers) as pool:
        for result in pool.imap_unordered(process_video, tasks):
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] {result}")

    print("Done!")


if __name__ == "__main__":
    main()
