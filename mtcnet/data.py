"""Video loading and generic manifest datasets for MTCNet."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_vocabulary(path: str | Path) -> list[str]:
    """Read one gloss token per line.

    Class id 0 is reserved for CTC blank; the first vocabulary line maps to id 1.
    Empty lines and comment lines beginning with ``#`` are ignored.
    """

    tokens: list[str] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            parts = line.split("\t")
            line = parts[-1].strip()
        tokens.append(line)
    if not tokens:
        raise ValueError(f"vocabulary is empty: {path}")
    return tokens


def token_to_id_map(vocabulary: list[str]) -> dict[str, int]:
    return {token: index + 1 for index, token in enumerate(vocabulary)}


def _sorted_image_paths(directory: Path) -> list[Path]:
    paths = [path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(paths, key=lambda path: path.name)


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _read_video(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"video contains no readable frames: {path}")
    return frames


def load_frames(path: str | Path, max_frames: int | None = None) -> list[np.ndarray]:
    path = Path(path)
    if path.is_dir():
        frames = [_read_image(image_path) for image_path in _sorted_image_paths(path)]
        if not frames:
            raise ValueError(f"directory contains no supported images: {path}")
    elif path.suffix.lower() in VIDEO_EXTENSIONS:
        frames = _read_video(path)
    elif path.suffix.lower() in IMAGE_EXTENSIONS:
        frames = [_read_image(path)]
    else:
        raise ValueError(f"unsupported media path: {path}")

    if max_frames is not None and len(frames) > max_frames:
        indices = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[index] for index in indices]
    return frames


def _temporal_scale(frames: list[np.ndarray], scale: float) -> list[np.ndarray]:
    if len(frames) <= 1:
        return frames
    new_length = max(1, int(round(len(frames) * scale)))
    indices = np.linspace(0, len(frames) - 1, new_length).round().astype(int)
    return [frames[index] for index in indices]


def preprocess_frames(
    frames: list[np.ndarray],
    *,
    train: bool = False,
    resize_size: int = 256,
    crop_size: int = 224,
    horizontal_flip_p: float = 0.5,
    temporal_scale_p: float = 0.2,
) -> torch.Tensor:
    """Resize/crop/normalize frames to ``[T, 3, crop_size, crop_size]``."""

    if train and random.random() < temporal_scale_p:
        frames = _temporal_scale(frames, random.uniform(0.8, 1.2))

    resized: list[np.ndarray] = []
    for frame in frames:
        height, width = frame.shape[:2]
        if height < width:
            new_height = resize_size
            new_width = int(round(width * resize_size / height))
        else:
            new_width = resize_size
            new_height = int(round(height * resize_size / width))
        resized.append(cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR))

    height, width = resized[0].shape[:2]
    if train:
        top = random.randint(0, max(0, height - crop_size))
        left = random.randint(0, max(0, width - crop_size))
        flip = random.random() < horizontal_flip_p
    else:
        top = max(0, (height - crop_size) // 2)
        left = max(0, (width - crop_size) // 2)
        flip = False

    tensors: list[torch.Tensor] = []
    for frame in resized:
        crop = frame[top : top + crop_size, left : left + crop_size]
        if crop.shape[0] != crop_size or crop.shape[1] != crop_size:
            crop = cv2.copyMakeBorder(
                crop,
                0,
                crop_size - crop.shape[0],
                0,
                crop_size - crop.shape[1],
                cv2.BORDER_REFLECT_101,
            )
        if flip:
            crop = np.ascontiguousarray(crop[:, ::-1])
        tensor = torch.from_numpy(crop).permute(2, 0, 1).float().div(255.0)
        tensors.append((tensor - IMAGENET_MEAN) / IMAGENET_STD)
    return torch.stack(tensors, dim=0)


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            row["_line_number"] = line_number
            rows.append(row)
        return rows

    delimiter = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        return [dict(row) for row in reader]


class SignVideoDataset(Dataset[dict[str, Any]]):
    """Generic CSLR manifest dataset.

    CSV/TSV columns accepted for media path: ``video``, ``path``, ``frames``.
    CSV/TSV columns accepted for labels: ``gloss``, ``glosses``, ``label``,
    ``text``. Labels are whitespace-separated gloss tokens.
    """

    def __init__(
        self,
        manifest: str | Path,
        vocabulary: list[str],
        *,
        train: bool = False,
        root: str | Path | None = None,
        max_frames: int | None = None,
        resize_size: int = 256,
        crop_size: int = 224,
    ) -> None:
        self.manifest = Path(manifest)
        self.rows = _read_manifest(self.manifest)
        self.vocabulary = vocabulary
        self.token_to_id = token_to_id_map(vocabulary)
        self.train = train
        self.root = Path(root) if root else self.manifest.parent
        self.max_frames = max_frames
        self.resize_size = resize_size
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _pick(row: dict[str, Any], names: tuple[str, ...]) -> str | None:
        for name in names:
            value = row.get(name)
            if value:
                return str(value)
        return None

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        media = self._pick(row, ("video", "path", "frames"))
        label = self._pick(row, ("gloss", "glosses", "label", "text"))
        if media is None or label is None:
            raise ValueError(f"manifest row {index} must contain a media path and label")

        media_path = Path(media)
        if not media_path.is_absolute():
            media_path = self.root / media_path
        frames = load_frames(media_path, max_frames=self.max_frames)
        video = preprocess_frames(
            frames,
            train=self.train,
            resize_size=self.resize_size,
            crop_size=self.crop_size,
        )
        glosses = label.strip().split()
        try:
            target = torch.tensor([self.token_to_id[token] for token in glosses], dtype=torch.long)
        except KeyError as exc:
            raise KeyError(f"unknown gloss token {exc.args[0]!r} in row {index}") from exc
        return {
            "video": video,
            "target": target,
            "video_length": torch.tensor(video.shape[0], dtype=torch.long),
            "target_length": torch.tensor(target.numel(), dtype=torch.long),
            "path": str(media_path),
            "glosses": glosses,
        }


def collate_sign_videos(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    max_time = max(sample["video"].shape[0] for sample in samples)
    channels, height, width = samples[0]["video"].shape[1:]
    videos = samples[0]["video"].new_zeros((len(samples), max_time, channels, height, width))
    video_lengths = torch.empty(len(samples), dtype=torch.long)
    targets = []
    target_lengths = torch.empty(len(samples), dtype=torch.long)
    paths: list[str] = []

    for index, sample in enumerate(samples):
        video = sample["video"]
        length = video.shape[0]
        videos[index, :length] = video
        video_lengths[index] = length
        targets.append(sample["target"])
        target_lengths[index] = sample["target_length"]
        paths.append(sample["path"])

    return {
        "videos": videos,
        "video_lengths": video_lengths,
        "targets": torch.cat(targets) if targets else torch.empty(0, dtype=torch.long),
        "target_lengths": target_lengths,
        "paths": paths,
    }
