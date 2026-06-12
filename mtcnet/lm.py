"""
Pure-Python N-gram Language Model for shallow-fusion CTC decoding.

No external dependencies required — uses only Python stdlib.

Shallow fusion formula applied during beam search:
    score(prefix) = CTC_log_prob + lm_weight * LM_log_prob + word_bonus * len(prefix)

Typical usage
-------------
# 1. Build LM from training glosses:
    python scripts/build_lm.py --manifest data/train.csv --output data/lm_trigram.json

# 2. Use during evaluation:
    python eval_wer.py ... --lm data/lm_trigram.json --lm-weight 0.5 --word-bonus 0.0
"""

from __future__ import annotations

import json
import math
from pathlib import Path


class NgramLM:
    """N-gram language model with Laplace (add-alpha) smoothing and stupid backoff.

    Trained from sign gloss sequences. Saved/loaded as a portable JSON file.

    Args:
        order: N-gram order (1=unigram, 2=bigram, 3=trigram). Default: 3.
        alpha: Laplace smoothing parameter (add-alpha). Default: 1.0.

    Example::

        lm = NgramLM(order=3)
        lm.train([["HELLO", "WEATHER", "RAIN"], ["HELLO", "SUN"]])
        lm.save("data/lm.json")

        lm2 = NgramLM.load("data/lm.json")
        score = lm2.log_prob(("HELLO",), "WEATHER")
    """

    # Stupid backoff penalty applied per backoff level (log scale).
    BACKOFF_PENALTY: float = math.log(0.4)

    # Special boundary tokens inserted around each sequence.
    BOS: str = "<s>"
    EOS: str = "</s>"
    UNK: str = "<unk>"

    def __init__(self, order: int = 3, alpha: float = 1.0) -> None:
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.alpha = alpha
        self.vocab: list[str] = []
        self.vocab_size: int = 0
        # counts[n][(ctx_word1, ctx_word2, ...)] = {word: count}
        # Index 0 unused; index 1 = unigram, index 2 = bigram, etc.
        self.counts: list[dict[tuple[str, ...], dict[str, int]]] = [
            {} for _ in range(order + 1)
        ]
        self._trained: bool = False
        self._num_sequences: int = 0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, sequences: list[list[str]]) -> None:
        """Build n-gram counts from a list of gloss sequences.

        Args:
            sequences: List of tokenised gloss sequences, e.g.
                [["HELLO", "WEATHER"], ["RAIN", "HELLO"]].
        """
        # Build vocabulary from all tokens (excluding BOS/EOS/UNK).
        vocab_set: set[str] = set()
        for seq in sequences:
            vocab_set.update(seq)
        self.vocab = sorted(vocab_set)
        self.vocab_size = len(self.vocab)
        self._num_sequences = len(sequences)

        # Count n-grams for all orders 1 .. self.order.
        for seq in sequences:
            # Pad with BOS tokens on the left and EOS on the right.
            padded: list[str] = [self.BOS] * (self.order - 1) + seq + [self.EOS]
            for n in range(1, self.order + 1):
                for i in range(len(padded) - n + 1):
                    gram = tuple(padded[i : i + n])
                    context: tuple[str, ...] = gram[:-1]
                    word: str = gram[-1]
                    if context not in self.counts[n]:
                        self.counts[n][context] = {}
                    self.counts[n][context][word] = (
                        self.counts[n][context].get(word, 0) + 1
                    )

        self._trained = True

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def log_prob(self, context: tuple[str, ...], word: str) -> float:
        """Compute log P(word | context) with smoothing and stupid backoff.

        Tries the highest-order match first, then backs off to lower orders
        with a fixed log penalty (``BACKOFF_PENALTY``) per backoff step.

        Args:
            context: Preceding words as a tuple. Length should be
                ``order - 1`` for the highest-order query.
            word: The next word to score.

        Returns:
            Natural log probability (always negative).
        """
        if not self._trained:
            raise RuntimeError("NgramLM has not been trained yet — call train() first.")

        # Number of extra special tokens: BOS, EOS, UNK.
        effective_vocab = self.vocab_size + 3

        # Try from full context down to unigram (stupid backoff).
        for n in range(len(context) + 1, 0, -1):
            ctx = context[-(n - 1) :] if n > 1 else ()
            order_counts = self.counts[n]
            if ctx in order_counts:
                ctx_counts = order_counts[ctx]
                ctx_total = sum(ctx_counts.values())
                word_count = ctx_counts.get(word, 0)
                # Laplace (add-alpha) smoothing.
                prob = (word_count + self.alpha) / (
                    ctx_total + self.alpha * effective_vocab
                )
                # Penalty for each backoff step we took.
                backoff_steps = len(context) + 1 - n
                return math.log(max(prob, 1e-300)) + self.BACKOFF_PENALTY * backoff_steps

        # Absolute fallback: uniform over vocabulary.
        return math.log(1.0 / max(1, effective_vocab))

    def sequence_log_prob(self, sequence: list[str]) -> float:
        """Compute total log P of a gloss sequence under the LM.

        Args:
            sequence: List of gloss tokens.

        Returns:
            Sum of log probabilities (natural log).
        """
        context: list[str] = [self.BOS] * (self.order - 1)
        total = 0.0
        for word in sequence + [self.EOS]:
            total += self.log_prob(tuple(context[-(self.order - 1) :]), word)
            context.append(word)
        return total

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save the language model to a JSON file.

        Args:
            path: Output file path (created with parent dirs if needed).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # JSON requires string keys — serialise context tuples as space-joined
        # strings. The empty tuple is stored as the special key "__EMPTY__".
        serialised_counts = []
        for order_dict in self.counts:
            serialised_counts.append(
                {
                    (" ".join(ctx) if ctx else "__EMPTY__"): word_counts
                    for ctx, word_counts in order_dict.items()
                }
            )

        data = {
            "order": self.order,
            "alpha": self.alpha,
            "vocab": self.vocab,
            "vocab_size": self.vocab_size,
            "num_sequences": self._num_sequences,
            "counts": serialised_counts,
        }
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[LM] Saved {self.order}-gram LM  ({self.vocab_size} vocab)  -> {path}")

    @classmethod
    def load(cls, path: str | Path) -> "NgramLM":
        """Load a language model from a JSON file.

        Args:
            path: Path to a previously saved LM JSON file.

        Returns:
            A ready-to-use :class:`NgramLM` instance.
        """
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        lm = cls(order=data["order"], alpha=data.get("alpha", 1.0))
        lm.vocab = data["vocab"]
        lm.vocab_size = data["vocab_size"]
        lm._num_sequences = data.get("num_sequences", 0)
        lm.counts = [
            {
                (tuple(ctx.split()) if ctx != "__EMPTY__" else ()): {
                    w: int(c) for w, c in word_counts.items()
                }
                for ctx, word_counts in order_dict.items()
            }
            for order_dict in data["counts"]
        ]
        lm._trained = True
        print(
            f"[LM] Loaded {lm.order}-gram LM  "
            f"({lm.vocab_size} vocab, trained on {lm._num_sequences} sequences)"
            f"  <- {path}"
        )
        return lm

    def __repr__(self) -> str:
        return (
            f"NgramLM(order={self.order}, alpha={self.alpha}, "
            f"vocab_size={self.vocab_size}, trained={self._trained})"
        )
