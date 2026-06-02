"""CTC decoding utilities for continuous sign language recognition."""

from __future__ import annotations

from collections import defaultdict
from math import log
from typing import Iterable

import torch
import torch.nn.functional as F


def _collapse_ctc_path(path: Iterable[int], blank: int) -> list[int]:
    collapsed: list[int] = []
    previous = blank
    for token in path:
        if token != blank and token != previous:
            collapsed.append(int(token))
        previous = int(token)
    return collapsed


def greedy_decode(
    logits: torch.Tensor,
    lengths: torch.Tensor | None = None,
    blank: int = 0,
) -> list[list[int]]:
    """Greedy CTC decoding.

    Args:
        logits: Tensor shaped ``[T, B, C]`` or ``[B, T, C]``.
        lengths: Valid sequence lengths for each sample.
        blank: CTC blank index.

    Returns:
        A list of token-id sequences, one per batch item.
    """

    if logits.dim() != 3:
        raise ValueError("logits must be a 3D tensor")
    if logits.shape[0] != (lengths[0].item() if lengths is not None and lengths.numel() == 1 else logits.shape[0]):
        # Prefer the model convention [T, B, C], but accept [B, T, C] when B is
        # clearly first. This keeps command-line inference forgiving.
        if lengths is not None and logits.shape[0] == lengths.numel():
            logits = logits.transpose(0, 1)

    time_steps, batch_size, _ = logits.shape
    if lengths is None:
        lengths = torch.full((batch_size,), time_steps, dtype=torch.long, device=logits.device)

    best = logits.argmax(dim=-1).transpose(0, 1)
    decoded: list[list[int]] = []
    for sample, valid_length in zip(best, lengths):
        decoded.append(_collapse_ctc_path(sample[: int(valid_length)].tolist(), blank))
    return decoded


def _logsumexp_pair(a: float, b: float) -> float:
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    if a > b:
        return a + log(1.0 + torch.exp(torch.tensor(b - a)).item())
    return b + log(1.0 + torch.exp(torch.tensor(a - b)).item())


def beam_search_decode(
    logits: torch.Tensor,
    lengths: torch.Tensor | None = None,
    blank: int = 0,
    beam_width: int = 3,
) -> list[list[int]]:
    """Prefix beam-search CTC decoding.

    The paper illustrates CTC beam search with ``K = 3``; this implementation
    keeps that as the default while allowing wider beams for real experiments.
    """

    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if logits.dim() != 3:
        raise ValueError("logits must be a 3D tensor shaped [T, B, C]")

    time_steps, batch_size, num_classes = logits.shape
    if lengths is None:
        lengths = torch.full((batch_size,), time_steps, dtype=torch.long, device=logits.device)
    log_probs = F.log_softmax(logits, dim=-1).detach().cpu()

    decoded: list[list[int]] = []
    for batch_index in range(batch_size):
        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -float("inf"))}
        valid_steps = int(lengths[batch_index])
        for time_index in range(valid_steps):
            next_beams: dict[tuple[int, ...], tuple[float, float]] = defaultdict(
                lambda: (-float("inf"), -float("inf"))
            )
            for prefix, (prob_blank, prob_non_blank) in beams.items():
                for token in range(num_classes):
                    token_prob = float(log_probs[time_index, batch_index, token])
                    next_blank, next_non_blank = next_beams[prefix]
                    if token == blank:
                        next_blank = _logsumexp_pair(next_blank, prob_blank + token_prob)
                        next_blank = _logsumexp_pair(next_blank, prob_non_blank + token_prob)
                        next_beams[prefix] = (next_blank, next_non_blank)
                        continue

                    extended = prefix + (token,)
                    last_token = prefix[-1] if prefix else None
                    if token == last_token:
                        repeated_blank, repeated_non_blank = next_beams[prefix]
                        repeated_non_blank = _logsumexp_pair(
                            repeated_non_blank, prob_non_blank + token_prob
                        )
                        next_beams[prefix] = (repeated_blank, repeated_non_blank)

                        extended_blank, extended_non_blank = next_beams[extended]
                        extended_non_blank = _logsumexp_pair(
                            extended_non_blank, prob_blank + token_prob
                        )
                        next_beams[extended] = (extended_blank, extended_non_blank)
                    else:
                        extended_blank, extended_non_blank = next_beams[extended]
                        total_prefix_prob = _logsumexp_pair(prob_blank, prob_non_blank)
                        extended_non_blank = _logsumexp_pair(
                            extended_non_blank, total_prefix_prob + token_prob
                        )
                        next_beams[extended] = (extended_blank, extended_non_blank)

            beams = dict(
                sorted(
                    next_beams.items(),
                    key=lambda item: _logsumexp_pair(item[1][0], item[1][1]),
                    reverse=True,
                )[:beam_width]
            )

        best_prefix = max(
            beams.items(),
            key=lambda item: _logsumexp_pair(item[1][0], item[1][1]),
        )[0]
        decoded.append(list(best_prefix))
    return decoded


def ids_to_tokens(sequences: Iterable[Iterable[int]], vocabulary: list[str]) -> list[list[str]]:
    """Map one-based CTC class ids to gloss strings.

    Class id 0 is reserved for blank, so id 1 maps to ``vocabulary[0]``.
    """

    output: list[list[str]] = []
    for sequence in sequences:
        output.append(
            [
                vocabulary[token_id - 1] if 0 < token_id <= len(vocabulary) else f"<{token_id}>"
                for token_id in sequence
            ]
        )
    return output
