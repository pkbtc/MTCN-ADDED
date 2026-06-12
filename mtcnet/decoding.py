"""CTC decoding utilities for continuous sign language recognition."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Iterable

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from .lm import NgramLM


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
    """log(exp(a) + exp(b)) in numerically stable pure-Python (no tensor allocs)."""
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    if a > b:
        return a + _log1p_exp(b - a)
    return b + _log1p_exp(a - b)


def _log1p_exp(x: float) -> float:
    """log(1 + exp(x)) — pure Python, zero allocations."""
    import math
    return math.log1p(math.exp(x)) if x < 20.0 else x


def beam_search_decode(
    logits: torch.Tensor,
    lengths: torch.Tensor | None = None,
    blank: int = 0,
    beam_width: int = 3,
    topk: int = 30,
) -> list[list[int]]:
    """Prefix beam-search CTC decoding with topk vocab pruning.

    At each timestep only the ``topk`` most probable tokens are expanded
    (instead of the full vocabulary), reducing inner-loop work by ~vocab/topk
    with negligible impact on WER because the pruned tokens carry <1% mass.
    """

    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if logits.dim() != 3:
        raise ValueError("logits must be a 3D tensor shaped [T, B, C]")

    NEG_INF = -float("inf")
    time_steps, batch_size, num_classes = logits.shape
    if lengths is None:
        lengths = torch.full((batch_size,), time_steps, dtype=torch.long, device=logits.device)

    # Compute log-probs on CPU once; shape [T, B, C]
    log_probs = F.log_softmax(logits.detach().cpu().float(), dim=-1)

    # topk pre-selection per step per sample: indices [T, B, topk]
    k = min(topk, num_classes)
    topk_vals, topk_ids = log_probs.topk(k, dim=-1)  # [T, B, k]

    decoded: list[list[int]] = []
    for b in range(batch_size):
        valid_steps = int(lengths[b])
        # Pre-extract to plain Python for tight inner loop (avoids tensor re-indexing)
        blank_lp: list[float] = log_probs[:valid_steps, b, blank].tolist()
        tok_vals: list[list[float]] = topk_vals[:valid_steps, b].tolist()  # [T, k]
        tok_ids:  list[list[int]]   = topk_ids[:valid_steps, b].tolist()   # [T, k]

        beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

        for t in range(valid_steps):
            next_beams: dict[tuple[int, ...], tuple[float, float]] = defaultdict(
                lambda: (NEG_INF, NEG_INF)
            )
            blp = blank_lp[t]
            t_vals = tok_vals[t]
            t_ids  = tok_ids[t]

            for prefix, (p_b, p_nb) in beams.items():
                # ── blank extension ────────────────────────────────────────
                nb, nnb = next_beams[prefix]
                next_beams[prefix] = (
                    _logsumexp_pair(_logsumexp_pair(nb, p_b + blp), p_nb + blp),
                    nnb,
                )

                last_tok = prefix[-1] if prefix else -1
                total_p = _logsumexp_pair(p_b, p_nb)

                # ── non-blank extensions (topk only) ──────────────────────
                for ki in range(k):
                    tok = t_ids[ki]
                    if tok == blank:
                        continue
                    lp_tok = t_vals[ki]
                    ext = prefix + (tok,)

                    if tok == last_tok:
                        # Repeated token: splits into two cases
                        nb, nnb = next_beams[prefix]
                        next_beams[prefix] = (nb, _logsumexp_pair(nnb, p_nb + lp_tok))

                        nb, nnb = next_beams[ext]
                        next_beams[ext] = (nb, _logsumexp_pair(nnb, p_b + lp_tok))
                    else:
                        nb, nnb = next_beams[ext]
                        next_beams[ext] = (nb, _logsumexp_pair(nnb, total_p + lp_tok))

            # Prune to beam_width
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


def beam_search_decode_lm(
    logits: torch.Tensor,
    lengths: torch.Tensor | None = None,
    vocabulary: list[str] | None = None,
    lm: "NgramLM | None" = None,
    lm_weight: float = 0.5,
    word_bonus: float = 0.0,
    blank: int = 0,
    beam_width: int = 5,
    topk: int = 30,
) -> list[list[int]]:
    """Prefix beam-search CTC decoding with optional shallow LM fusion.

    Applies shallow fusion at each timestep::

        score(prefix) = CTC_log_prob
                      + lm_weight * LM_log_prob(new_word | prefix_context)
                      + word_bonus * len(prefix)

    The word_bonus term (insertion bonus) compensates for CTC over-producing blanks.

    Args:
        logits: ``[T, B, C]`` CTC logits (softmax applied internally).
        lengths: ``[B]`` valid frame counts per sample.
        vocabulary: List of gloss strings (index 0 = class id 1).
            Required when ``lm`` is provided.
        lm: Trained NgramLM instance, or None for standard beam search.
        lm_weight: Weight lambda for LM log-probability. Typical range: 0.3 - 0.8.
        word_bonus: Length bonus added per non-blank token. Default: 0.0.
        blank: CTC blank index (default 0).
        beam_width: Number of active hypotheses to keep.
        topk: Top-k vocabulary pruning per timestep.

    Returns:
        List of decoded token-id sequences (one per batch item).
    """
    if lm is None:
        # No LM — fall back to the standard beam search.
        return beam_search_decode(logits, lengths, blank=blank, beam_width=beam_width, topk=topk)

    if vocabulary is None:
        raise ValueError("vocabulary must be provided when lm is not None")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if logits.dim() != 3:
        raise ValueError("logits must be a 3D tensor shaped [T, B, C]")

    NEG_INF = -float("inf")
    time_steps, batch_size, num_classes = logits.shape
    if lengths is None:
        lengths = torch.full((batch_size,), time_steps, dtype=torch.long, device=logits.device)

    log_probs = F.log_softmax(logits.detach().cpu().float(), dim=-1)
    k = min(topk, num_classes)
    topk_vals, topk_ids = log_probs.topk(k, dim=-1)  # [T, B, k]

    lm_order = lm.order

    def _lm_score(prefix_ids: tuple[int, ...], next_id: int) -> float:
        """LM log P(next_word | prefix_context)."""
        ctx_words = tuple(
            vocabulary[tid - 1]
            for tid in prefix_ids[-(lm_order - 1):]
            if 0 < tid <= len(vocabulary)
        )
        next_word = vocabulary[next_id - 1] if 0 < next_id <= len(vocabulary) else lm.UNK
        return lm.log_prob(ctx_words, next_word)

    decoded: list[list[int]] = []

    for b in range(batch_size):
        valid_steps = int(lengths[b])
        blank_lp: list[float] = log_probs[:valid_steps, b, blank].tolist()
        tok_vals: list[list[float]] = topk_vals[:valid_steps, b].tolist()
        tok_ids:  list[list[int]]   = topk_ids[:valid_steps, b].tolist()

        # beams: prefix_ids -> (p_blank, p_nonblank, lm_log_prob_accumulated)
        beams: dict[tuple[int, ...], tuple[float, float, float]] = {
            (): (0.0, NEG_INF, 0.0)
        }

        for t in range(valid_steps):
            next_beams: dict[tuple[int, ...], tuple[float, float, float]] = defaultdict(
                lambda: (NEG_INF, NEG_INF, NEG_INF)
            )
            blp = blank_lp[t]
            t_vals = tok_vals[t]
            t_ids  = tok_ids[t]

            for prefix, (p_b, p_nb, lm_acc) in beams.items():
                # ── blank extension ─────────────────────────────────────────
                nb, nnb, prev_lm = next_beams[prefix]
                next_beams[prefix] = (
                    _logsumexp_pair(_logsumexp_pair(nb, p_b + blp), p_nb + blp),
                    nnb,
                    lm_acc,
                )

                last_tok = prefix[-1] if prefix else -1
                total_p = _logsumexp_pair(p_b, p_nb)

                # ── non-blank extensions ────────────────────────────────────
                for ki in range(k):
                    tok = t_ids[ki]
                    if tok == blank:
                        continue
                    lp_tok = t_vals[ki]
                    lm_delta = lm_weight * _lm_score(prefix, tok)
                    ext = prefix + (tok,)

                    if tok == last_tok:
                        # Repeated token: split into two cases.
                        nb, nnb, lm_a = next_beams[prefix]
                        next_beams[prefix] = (nb, _logsumexp_pair(nnb, p_nb + lp_tok), lm_a)

                        nb, nnb, lm_a = next_beams[ext]
                        next_beams[ext] = (
                            nb,
                            _logsumexp_pair(nnb, p_b + lp_tok + lm_delta + word_bonus),
                            lm_acc + lm_delta,
                        )
                    else:
                        nb, nnb, lm_a = next_beams[ext]
                        next_beams[ext] = (
                            nb,
                            _logsumexp_pair(nnb, total_p + lp_tok + lm_delta + word_bonus),
                            lm_acc + lm_delta,
                        )

            # Prune to beam_width.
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
