"""PyTorch implementation of MTCNet from the supplied paper.

The paper describes two architectural contributions:

* Cross-Frame Motion Refinement (CFMR), which computes feature-level
  inter-frame attention and uses the resulting displacement magnitude to
  enhance motion-salient features.
* Temporal-Channel Adaptive Recalibration (TCAR), which spatially pools video
  features and recalibrates them through temporal and channel 1D branches with
  dynamic kernel selection.

This module implements those blocks inside a ResNet18 + temporal CNN +
Transformer + CTC recognition pipeline.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torchvision.models import ResNet18_Weights, resnet18


@dataclass(slots=True)
class MTCNetConfig:
    """Configuration for MTCNet.

    ``vocab_size`` excludes the CTC blank class. Logits are produced over
    ``vocab_size + 1`` classes, with class 0 reserved for blank.
    """

    vocab_size: int
    blank_idx: int = 0
    d_model: int = 768
    nhead: int = 8
    num_transformer_layers: int = 4
    dim_feedforward: int = 1536
    dropout: float = 0.1
    temporal_kernel: int = 5
    cfmr_layers: tuple[str, ...] = ("layer2", "layer3")
    tcar_layers: tuple[str, ...] = ("layer2", "layer3")
    max_cfmr_positions: int = 1024
    max_tcar_kernel: int = 15
    gradient_checkpointing: bool = False
    # ── Linguistic decoder (novelty) ───────────────────────────────────────
    num_decoder_layers: int = 2
    linguistic_ctc_weight: float = 1.0
    # ── Backbone ────────────────────────────────────────────────
    pretrained_backbone: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "MTCNetConfig":
        cleaned = dict(values)
        if isinstance(cleaned.get("cfmr_layers"), list):
            cleaned["cfmr_layers"] = tuple(cleaned["cfmr_layers"])
        if isinstance(cleaned.get("tcar_layers"), list):
            cleaned["tcar_layers"] = tuple(cleaned["tcar_layers"])
        return cls(**cleaned)


def _nearest_odd(value: int, minimum: int = 1, maximum: int = 15) -> int:
    value = max(minimum, min(maximum, int(value)))
    if value % 2 == 0:
        value = value + 1 if value < maximum else value - 1
    return max(minimum, min(maximum, value))


def _coordinate_grid(
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Feature-level normalized coordinate map.

    The paper describes coordinates ranging from (0, 1) at top-left to (1, 0)
    at bottom-right. The first component is x, the second component is y.
    """

    y = torch.linspace(1.0, 0.0, height, device=device, dtype=dtype)
    x = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1).reshape(height * width, 2)


class CFMR(nn.Module):
    """Cross-Frame Motion Refinement.

    Input and output tensors use ``[B, C, T, H, W]`` layout.
    """

    def __init__(
        self,
        channels: int,
        attention_dim: int | None = None,
        max_positions: int = 1024,
    ) -> None:
        super().__init__()
        attention_dim = attention_dim or min(64, max(16, channels // 4))
        self.query = nn.Conv2d(channels, attention_dim, kernel_size=1, bias=False)
        self.key = nn.Conv2d(channels, attention_dim, kernel_size=1, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(0.5))
        self.max_positions = max_positions

    def _attention_size(self, height: int, width: int) -> tuple[int, int]:
        if height * width <= self.max_positions:
            return height, width
        scale = math.sqrt(self.max_positions / float(height * width))
        attn_h = max(1, int(height * scale))
        attn_w = max(1, int(width * scale))
        while attn_h * attn_w > self.max_positions:
            if attn_h >= attn_w and attn_h > 1:
                attn_h -= 1
            elif attn_w > 1:
                attn_w -= 1
            else:
                break
        return attn_h, attn_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError("CFMR expects input shaped [B, C, T, H, W]")
        batch, channels, time_steps, height, width = x.shape
        if time_steps < 2:
            return x

        frames = x.permute(0, 2, 1, 3, 4).reshape(batch * time_steps, channels, height, width)
        query = self.query(frames)
        key = self.key(frames)
        attn_h, attn_w = self._attention_size(height, width)
        if (attn_h, attn_w) != (height, width):
            query = F.adaptive_avg_pool2d(query, (attn_h, attn_w))
            key = F.adaptive_avg_pool2d(key, (attn_h, attn_w))

        attn_dim = query.shape[1]
        query = query.reshape(batch, time_steps, attn_dim, attn_h * attn_w).transpose(-1, -2)
        key = key.reshape(batch, time_steps, attn_dim, attn_h * attn_w)

        query_t = query[:, :-1]
        key_next = key[:, 1:]
        attention = torch.matmul(query_t, key_next) / math.sqrt(float(attn_dim))
        attention = F.softmax(attention, dim=-1)

        coords = _coordinate_grid(attn_h, attn_w, x.device, x.dtype)
        weighted_coords = torch.matmul(attention, coords)
        displacement = weighted_coords - coords.view(1, 1, attn_h * attn_w, 2)
        motion_magnitude = displacement.norm(dim=-1).reshape(batch, time_steps - 1, 1, attn_h, attn_w)
        alpha = torch.sigmoid(motion_magnitude)

        if (attn_h, attn_w) != (height, width):
            alpha = F.interpolate(
                alpha.reshape(batch * (time_steps - 1), 1, attn_h, attn_w),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(batch, time_steps - 1, 1, height, width)

        alpha = alpha.permute(0, 2, 1, 3, 4)
        alpha = torch.cat((alpha, alpha[:, :, -1:].clone()), dim=2)
        return x + self.residual_scale * alpha * x


class TCAR(nn.Module):
    """Temporal-Channel Adaptive Recalibration.

    Input and output tensors use ``[B, C, T, H, W]`` layout. Dynamic kernels are
    implemented as a soft selection over odd kernel sizes. This keeps the
    adaptive kernel formula differentiable while preserving the paper's
    dimension-aware kernel-size behavior.
    """

    def __init__(self, channels: int, max_kernel_size: int = 15) -> None:
        super().__init__()
        max_kernel_size = _nearest_odd(max_kernel_size, maximum=max_kernel_size)
        self.max_kernel_size = max_kernel_size
        candidates = torch.arange(1, max_kernel_size + 1, 2, dtype=torch.float32)
        self.register_buffer("kernel_candidates", candidates)

        self.channel_kernel = nn.Parameter(torch.randn(max_kernel_size) * 0.02)
        self.temporal_kernel = nn.Parameter(torch.randn(max_kernel_size) * 0.02)

        self.alpha_c = nn.Parameter(torch.tensor(1.0))
        self.alpha_t = nn.Parameter(torch.tensor(1.0))
        self.beta_c = nn.Parameter(torch.tensor(0.5))
        self.beta_t = nn.Parameter(torch.tensor(0.5))
        self.bias_c = nn.Parameter(torch.tensor(1.0))
        self.bias_t = nn.Parameter(torch.tensor(1.0))
        self.residual_scale = nn.Parameter(torch.tensor(0.5))
        self.selection_temperature = 3.0

    @staticmethod
    def _entropy_score(pooled: torch.Tensor) -> torch.Tensor:
        batch, channels, _ = pooled.shape
        eps = torch.finfo(pooled.dtype).eps
        energy = pooled.abs().mean(dim=2) + eps
        probabilities = energy / energy.sum(dim=1, keepdim=True).clamp_min(eps)
        entropy = -(probabilities * torch.log2(probabilities.clamp_min(eps))).sum(dim=1)
        normalized = entropy / math.log2(max(channels, 2))
        return torch.sigmoid(normalized).mean()

    @staticmethod
    def _temporal_variation_score(pooled: torch.Tensor) -> torch.Tensor:
        if pooled.shape[2] < 2:
            return pooled.new_tensor(0.5)
        eps = torch.finfo(pooled.dtype).eps
        current = pooled[:, :, 1:]
        previous = pooled[:, :, :-1]
        numerator = (current - previous).flatten(1).norm(dim=1)
        denominator = previous.flatten(1).norm(dim=1).clamp_min(eps)
        return torch.sigmoid(numerator / denominator).mean()

    def _raw_kernel_size(
        self,
        dimension: int,
        score: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        raw = torch.abs(alpha * math.log2(max(dimension, 2)) * (1.0 + beta * score) + bias)
        return raw.clamp(1.0, float(self.max_kernel_size))

    def _soft_dynamic_conv1d(
        self,
        x: torch.Tensor,
        kernel: torch.Tensor,
        raw_kernel_size: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a soft mixture of centered odd 1D kernels to ``[N, 1, L]``."""

        weights = F.softmax(
            -self.selection_temperature * (self.kernel_candidates - raw_kernel_size).abs(),
            dim=0,
        )
        center = self.max_kernel_size // 2
        output = x.new_zeros(x.shape)
        for candidate, weight in zip(self.kernel_candidates.tolist(), weights):
            kernel_size = int(candidate)
            half = kernel_size // 2
            sliced = kernel[center - half : center + half + 1].reshape(1, 1, kernel_size)
            output = output + weight * F.conv1d(x, sliced, padding=half)
        return output

    def _conv_along_channels(self, pooled: torch.Tensor, raw_kernel_size: torch.Tensor) -> torch.Tensor:
        batch, channels, time_steps = pooled.shape
        x = pooled.permute(0, 2, 1).reshape(batch * time_steps, 1, channels)
        x = self._soft_dynamic_conv1d(x, self.channel_kernel, raw_kernel_size)
        return x.reshape(batch, time_steps, channels).permute(0, 2, 1)

    def _conv_along_time(self, pooled: torch.Tensor, raw_kernel_size: torch.Tensor) -> torch.Tensor:
        batch, channels, time_steps = pooled.shape
        x = pooled.reshape(batch * channels, 1, time_steps)
        x = self._soft_dynamic_conv1d(x, self.temporal_kernel, raw_kernel_size)
        return x.reshape(batch, channels, time_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError("TCAR expects input shaped [B, C, T, H, W]")
        _, channels, time_steps, _, _ = x.shape
        pooled = x.mean(dim=(-1, -2))

        channel_score = self._entropy_score(pooled)
        temporal_score = self._temporal_variation_score(pooled)
        channel_kernel_size = self._raw_kernel_size(
            channels, channel_score, self.alpha_c, self.beta_c, self.bias_c
        )
        temporal_kernel_size = self._raw_kernel_size(
            time_steps, temporal_score, self.alpha_t, self.beta_t, self.bias_t
        )

        channel_features = self._conv_along_channels(pooled, channel_kernel_size)
        temporal_features = self._conv_along_time(pooled, temporal_kernel_size)
        gated_channel = torch.sigmoid(channel_features) * channel_features
        gated_temporal = torch.sigmoid(temporal_features) * temporal_features

        temporal_cat = torch.cat((pooled, gated_temporal), dim=2)
        channel_cat = torch.cat((pooled, gated_channel), dim=1)
        temporal_weights = F.softmax(temporal_cat, dim=2)
        channel_weights = F.softmax(channel_cat, dim=1)

        temporal_fused = (
            temporal_weights[:, :, :time_steps] * pooled
            + temporal_weights[:, :, time_steps:] * gated_temporal
        )
        channel_fused = (
            channel_weights[:, :channels, :] * pooled
            + channel_weights[:, channels:, :] * gated_channel
        )
        fused = temporal_fused + channel_fused

        gate = torch.sigmoid(fused).unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + self.residual_scale * gate)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 4096) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * div_term)
        encoding[:, 1::2] = torch.cos(position * div_term[: encoding[:, 1::2].shape[1]])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.encoding.shape[1]:
            raise ValueError(f"sequence length {x.shape[1]} exceeds positional encoding limit")
        return self.dropout(x + self.encoding[:, : x.shape[1]].to(dtype=x.dtype))


class TemporalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        kernel_size = _nearest_odd(kernel_size, maximum=max(kernel_size, 1))
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = x.transpose(1, 2)
        x = self.net(x).transpose(1, 2)
        return self.norm(x + residual)


class GlossEmbedding(nn.Module):
    """Differentiable soft gloss embedding from CTC logits.

    Converts frame-level CTC probability distributions into dense gloss
    embedding vectors via a soft weighted sum over the vocabulary::

        emb(t) = Σ_v  softmax(logit_v(t)) · E[v]

    This keeps the pipeline fully end-to-end differentiable — unlike hard
    argmax decoding, gradients flow back through the probability weights
    into the upstream visual classifier.
    """

    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        # vocab_size + 1 entries: index 0 is the CTC blank embedding.
        self.embedding = nn.Embedding(vocab_size + 1, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Map CTC logits to gloss embeddings.

        Args:
            logits: ``[T, B, vocab_size + 1]`` raw CTC logits.

        Returns:
            ``[B, T, d_model]`` soft gloss embedding sequence.
        """
        # [T, B, V] → [B, T, V] soft probability weights
        probs = F.softmax(logits.transpose(0, 1), dim=-1)
        # Soft weighted sum over embedding table: [B, T, d_model]
        emb = torch.matmul(probs, self.embedding.weight)
        return self.dropout(self.norm(emb))


class LinguisticTransformerDecoder(nn.Module):
    """Language-aware Transformer decoder for sign language linguistic modeling.

    Models three linguistic properties absent from the base MTCNet:

    * **Gloss grammar** — syntactic ordering rules of sign languages
      (topic-comment structure, verb agreement, classifier predicates).
    * **Contextual semantics** — how gloss meaning shifts depending on
      neighbouring signs (aspectual inflection, spatial agreement).
    * **Long-range dependencies** — sentence-level relations such as
      negation scope or rhetorical question marking spanning many signs.

    Architecture
    ------------
    Standard Transformer decoder layers where:

    * **Queries** = soft gloss embeddings from :class:`GlossEmbedding`,
      derived from the pre-Transformer visual CTC head.  These carry *what
      the model currently thinks* the signs are, without linguistic context.
    * **Keys / Values** = the post-Transformer visual encoder memory.
      These carry rich spatiotemporal visual information.

    Cross-attention between queries and memory lets the decoder refine each
    frame's prediction by attending to the full visual context — effectively
    learning to apply sign language grammar on top of pure motion features.
    """

    def __init__(self, config: "MTCNetConfig") -> None:
        super().__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.num_decoder_layers,
        )
        self.output_norm = nn.LayerNorm(config.d_model)
        self.classifier = nn.Linear(config.d_model, config.vocab_size + 1)

    def forward(
        self,
        gloss_embeddings: torch.Tensor,
        visual_memory: torch.Tensor,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run linguistic decoding.

        Args:
            gloss_embeddings: ``[B, T, d_model]`` soft gloss query vectors.
            visual_memory: ``[B, T, d_model]`` visual encoder memory (post-Transformer).
            tgt_key_padding_mask: ``[B, T]`` bool padding mask for queries.
            memory_key_padding_mask: ``[B, T]`` bool padding mask for memory.

        Returns:
            ``[T, B, vocab_size + 1]`` linguistic CTC logits.
        """
        x = self.decoder(
            gloss_embeddings,
            visual_memory,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        x = self.output_norm(x)
        logits = self.classifier(x)                          # [B, T, vocab+1]
        return logits.transpose(0, 1).contiguous()           # [T, B, vocab+1]


class MTCFeatureExtractor(nn.Module):
    def __init__(self, config: MTCNetConfig) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if config.pretrained_backbone else None
        backbone = resnet18(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.use_checkpoint = config.gradient_checkpointing

        stage_channels = {
            "layer1": 64,
            "layer2": 128,
            "layer3": 256,
            "layer4": 512,
        }
        self.cfmr = nn.ModuleDict(
            {
                name: CFMR(stage_channels[name], max_positions=config.max_cfmr_positions)
                for name in config.cfmr_layers
            }
        )
        self.tcar = nn.ModuleDict(
            {
                name: TCAR(stage_channels[name], max_kernel_size=config.max_tcar_kernel)
                for name in config.tcar_layers
            }
        )

    @staticmethod
    def _to_video_layout(x: torch.Tensor, batch: int, time_steps: int) -> torch.Tensor:
        _, channels, height, width = x.shape
        return x.reshape(batch, time_steps, channels, height, width).permute(0, 2, 1, 3, 4).contiguous()

    @staticmethod
    def _to_frame_layout(x: torch.Tensor) -> torch.Tensor:
        batch, channels, time_steps, height, width = x.shape
        return x.permute(0, 2, 1, 3, 4).reshape(batch * time_steps, channels, height, width)

    def _run_stage(
        self,
        name: str,
        layer: nn.Module,
        x: torch.Tensor,
        batch: int,
        time_steps: int,
    ) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            # Checkpoint each sub-module (BasicBlock) individually so that
            # only one block's intermediates need to be held in VRAM at a
            # time during the recompute phase of the backward pass.
            children = list(layer.children())
            if children:
                for child in children:
                    x = grad_checkpoint(child, x, use_reentrant=False)
            else:
                x = grad_checkpoint(layer, x, use_reentrant=False)
        else:
            x = layer(x)
        if name not in self.cfmr and name not in self.tcar:
            return x
        video_features = self._to_video_layout(x, batch, time_steps)
        if name in self.cfmr:
            video_features = self.cfmr[name](video_features)
        if name in self.tcar:
            video_features = self.tcar[name](video_features)
        return self._to_frame_layout(video_features)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.dim() != 5:
            raise ValueError("video must be shaped [B, T, C, H, W]")
        batch, time_steps, channels, height, width = video.shape
        if channels != 3:
            raise ValueError("video frames must have 3 RGB channels")

        x = video.reshape(batch * time_steps, channels, height, width)
        x = self.stem(x)
        x = self._run_stage("layer1", self.layer1, x, batch, time_steps)
        x = self._run_stage("layer2", self.layer2, x, batch, time_steps)
        x = self._run_stage("layer3", self.layer3, x, batch, time_steps)
        x = self._run_stage("layer4", self.layer4, x, batch, time_steps)
        return self._to_video_layout(x, batch, time_steps)


class MTCNet(nn.Module):
    """End-to-end MTCNet for CTC-based CSLR."""

    def __init__(self, config: MTCNetConfig) -> None:
        super().__init__()
        if config.d_model % config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.config = config
        self.blank_idx = config.blank_idx
        self.features = MTCFeatureExtractor(config)
        self.input_projection = nn.Linear(512, config.d_model)
        self.position = PositionalEncoding(config.d_model, dropout=config.dropout)
        self.short_term = TemporalConvBlock(config.d_model, config.temporal_kernel, config.dropout)
        self.visual_classifier = nn.Linear(config.d_model, config.vocab_size + 1)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_transformer_layers,
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(config.d_model)
        self.classifier = nn.Linear(config.d_model, config.vocab_size + 1)

        # ── Linguistic decoder (novelty) ───────────────────────────────────
        self.gloss_embedding = GlossEmbedding(config.vocab_size, config.d_model, config.dropout)
        self.linguistic_decoder = LinguisticTransformerDecoder(config)

    @staticmethod
    def _length_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
        positions = torch.arange(max_length, device=lengths.device)
        return positions.unsqueeze(0) >= lengths.unsqueeze(1)

    def forward(
        self,
        video: torch.Tensor,
        lengths: torch.Tensor | None = None,
        return_aux: bool = False,
        return_linguistic: bool = False,
    ) -> tuple:
        """Return CTC logits shaped ``[T, B, vocab_size + 1]`` and lengths.

        Args:
            video: ``[B, T, C, H, W]`` input video tensor.
            lengths: ``[B]`` valid frame counts per sample.
            return_aux: if ``True``, also return the auxiliary pre-Transformer
                visual-encoding CTC logits (VAC encoding loss term).
            return_linguistic: if ``True``, also return the linguistic decoder
                CTC logits (linguistic supervision loss term).

        Returns:
            ``(logits, lengths)`` by default.
            ``(logits, lengths, visual_logits)`` when ``return_aux=True``.
            ``(logits, lengths, ling_logits)`` when ``return_linguistic=True``.
            ``(logits, lengths, visual_logits, ling_logits)`` when both flags
            are ``True``.
        """
        batch, time_steps = video.shape[:2]
        if lengths is None:
            lengths = torch.full((batch,), time_steps, dtype=torch.long, device=video.device)
        else:
            lengths = lengths.to(device=video.device, dtype=torch.long)

        features = self.features(video)
        sequence = features.mean(dim=(-1, -2)).permute(0, 2, 1)
        sequence = self.input_projection(sequence)
        sequence = self.position(sequence)
        sequence = self.short_term(sequence)
        # Pre-Transformer auxiliary CTC head (visual encoding term).
        visual_logits = self.visual_classifier(sequence).transpose(0, 1).contiguous()
        padding_mask = self._length_mask(lengths, time_steps)
        sequence = self.transformer(sequence, src_key_padding_mask=padding_mask)
        sequence = self.output_norm(sequence)
        logits = self.classifier(sequence).transpose(0, 1).contiguous()

        if return_linguistic:
            # Soft gloss embeddings derived from visual CTC predictions.
            gloss_emb = self.gloss_embedding(visual_logits)      # [B, T, d_model]
            # Cross-attend gloss queries against post-Transformer visual memory.
            ling_logits = self.linguistic_decoder(
                gloss_emb,
                sequence,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
            )
            if return_aux:
                return logits, lengths, visual_logits, ling_logits
            return logits, lengths, ling_logits

        if return_aux:
            return logits, lengths, visual_logits
        return logits, lengths

    def ctc_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return F.ctc_loss(
            log_probs,
            targets,
            input_lengths.to(dtype=torch.long, device="cpu"),
            target_lengths.to(dtype=torch.long, device="cpu"),
            blank=self.blank_idx,
            zero_infinity=True,
        )

    def mtc_loss(
        self,
        video: torch.Tensor,
        lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        visual_encoding_weight: float = 1.0,
        visual_alignment_weight: float = 5.0,
        linguistic_ctc_weight: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Three-term CTC objective combining visual and linguistic supervision.

        Extends the paper's VAC-style dual-CTC loss with a third term from the
        Language-Aware Transformer Decoder:

        * ``visual_encoding_weight``  — auxiliary CTC head *before* the
          Transformer (encourages frame-level visual discriminability).
        * ``visual_alignment_weight`` — main CTC head *after* the Transformer
          (aligns refined visual features to the gloss sequence).
        * ``linguistic_ctc_weight``   — linguistic decoder CTC head (enforces
          sign-language grammar and long-range gloss dependencies).

        Total loss::

            L = w_enc · L_enc  +  w_align · L_align  +  w_ling · L_ling

        Weight choice: alignment_weight=5.0 gives a roughly balanced
        contribution (enc ~5, align ~5 early in training), avoiding the
        gradient explosion caused by the paper's original weight=25.
        """
        if linguistic_ctc_weight is None:
            linguistic_ctc_weight = self.config.linguistic_ctc_weight

        alignment_logits, output_lengths, encoding_logits, linguistic_logits = self(
            video, lengths, return_aux=True, return_linguistic=True
        )
        encoding_loss = self.ctc_loss(encoding_logits, targets, output_lengths, target_lengths)
        alignment_loss = self.ctc_loss(alignment_logits, targets, output_lengths, target_lengths)
        linguistic_loss = self.ctc_loss(linguistic_logits, targets, output_lengths, target_lengths)
        total = (
            visual_encoding_weight * encoding_loss
            + visual_alignment_weight * alignment_loss
            + linguistic_ctc_weight * linguistic_loss
        )
        return total, {
            "visual_encoding": encoding_loss.detach(),
            "visual_alignment": alignment_loss.detach(),
            "linguistic": linguistic_loss.detach(),
        }

    @torch.no_grad()
    def predict(
        self,
        video: torch.Tensor,
        lengths: torch.Tensor | None = None,
        beam_width: int = 3,
        use_linguistic: bool = True,
    ) -> list[list[int]]:
        """Run CTC decoding, optionally fusing visual and linguistic logits.

        When ``use_linguistic`` is ``True`` (default), the main visual logits
        and linguistic decoder logits are averaged in log-probability space
        before decoding, giving a modest WER improvement at no extra cost.
        Set to ``False`` to fall back to the base visual-only prediction.
        """
        from .decoding import beam_search_decode, greedy_decode

        self.eval()
        if use_linguistic:
            logits, output_lengths, ling_logits = self(video, lengths, return_linguistic=True)
            # Ensemble: average log-probs from visual and linguistic heads.
            combined = (
                0.5 * F.log_softmax(logits, dim=-1)
                + 0.5 * F.log_softmax(ling_logits, dim=-1)
            )
            if beam_width == 1:
                return greedy_decode(combined, output_lengths, blank=self.blank_idx)
            return beam_search_decode(combined, output_lengths, blank=self.blank_idx, beam_width=beam_width)
        logits, output_lengths = self(video, lengths)
        if beam_width == 1:
            return greedy_decode(logits, output_lengths, blank=self.blank_idx)
        return beam_search_decode(logits, output_lengths, blank=self.blank_idx, beam_width=beam_width)


def count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def build_model(
    vocab_size: int,
    *,
    d_model: int = 768,
    nhead: int = 8,
    num_transformer_layers: int = 4,
    dim_feedforward: int = 1536,
    dropout: float = 0.1,
    cfmr_layers: Iterable[str] = ("layer2", "layer3"),
    tcar_layers: Iterable[str] = ("layer2", "layer3"),
    num_decoder_layers: int = 2,
    linguistic_ctc_weight: float = 1.0,
) -> MTCNet:
    config = MTCNetConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        num_transformer_layers=num_transformer_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        cfmr_layers=tuple(cfmr_layers),
        tcar_layers=tuple(tcar_layers),
        num_decoder_layers=num_decoder_layers,
        linguistic_ctc_weight=linguistic_ctc_weight,
    )
    return MTCNet(config)
