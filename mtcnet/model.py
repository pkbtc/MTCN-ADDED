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
    # ── Regularisation ─────────────────────────────────────────────────────
    drop_path_rate: float = 0.1
    feature_dropout: float = 0.1
    # ── Linguistic decoder (novelty) ───────────────────────────────────────
    num_decoder_layers: int = 2
    linguistic_ctc_weight: float = 1.0
    # ── Backbone ────────────────────────────────────────────────
    pretrained_backbone: bool = True
    # ── Architectural improvements (v3) ────────────────────────────────────
    use_spatial_attention: bool = True
    temporal_stride: int = 2
    multi_scale_kernels: tuple[int, ...] = (3, 5, 7)
    freeze_backbone_epochs: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "MTCNetConfig":
        cleaned = dict(values)
        if isinstance(cleaned.get("cfmr_layers"), list):
            cleaned["cfmr_layers"] = tuple(cleaned["cfmr_layers"])
        if isinstance(cleaned.get("tcar_layers"), list):
            cleaned["tcar_layers"] = tuple(cleaned["tcar_layers"])
        if isinstance(cleaned.get("multi_scale_kernels"), list):
            cleaned["multi_scale_kernels"] = tuple(cleaned["multi_scale_kernels"])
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
        """Vectorized soft 1D kernel mixture via a single conv call.

        Builds a filter bank of shape ``[n_candidates, 1, max_kernel_size]``
        using broadcast masking (no Python loop) then applies all filters in
        one ``F.conv1d`` call, avoiding repeated kernel launches on the GPU.
        """
        weights = F.softmax(
            -self.selection_temperature * (self.kernel_candidates - raw_kernel_size).abs(),
            dim=0,
        )  # [n_candidates]

        # Build filter bank without a Python loop.
        # For candidate k, valid positions are those within half=k//2 of center.
        center = self.max_kernel_size // 2
        positions = torch.arange(self.max_kernel_size, device=kernel.device)  # [max_k]
        halves = (self.kernel_candidates.long() // 2)                         # [n_cand]
        mask = (positions.unsqueeze(0) - center).abs() <= halves.unsqueeze(1) # [n_cand, max_k]
        bank = (kernel * mask).unsqueeze(1)  # [n_candidates, 1, max_kernel_size]

        # Single conv: x [N, 1, L] → out [N, n_candidates, L]
        out = F.conv1d(x, bank, padding=center)

        # Weighted sum over candidates → [N, 1, L]
        return (out * weights.view(1, -1, 1)).sum(dim=1, keepdim=True)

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


class DropPath(nn.Module):
    """Stochastic Depth (Huang et al. 2016) — drop entire residual branches.

    During training, each sample's residual path is zeroed with probability
    ``drop_prob`` and rescaled by ``1 / (1 - drop_prob)`` otherwise.  At
    inference time the module is an identity.  Linearly increasing
    ``drop_prob`` across Transformer layers (0 → max) is the standard
    schedule from DeiT and Swin Transformer.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = (torch.rand(shape, dtype=x.dtype, device=x.device) + keep).floor_()
        return x * mask / keep


class SpatialAttentionPool(nn.Module):
    """Learnable spatial attention pooling replacing global average pooling.

    Instead of collapsing the 7×7 spatial grid with ``mean()``, this module
    learns a per-frame attention map that weights spatial positions differently.
    This preserves hand shape, hand position, and two-handed spatial
    relationships — critical cues that mean pooling destroys.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attn_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool ``[B, C, T, H, W]`` to ``[B, T, C]`` via spatial attention."""
        B, C, T, H, W = x.shape
        # Reshape to process all frames at once
        frames = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        # Compute spatial attention weights: [B*T, 1, H, W]
        attn = self.attn_conv(frames)
        attn = attn.view(B * T, 1, H * W)
        attn = F.softmax(attn, dim=-1)
        # Weighted spatial pooling
        flat = frames.view(B * T, C, H * W)      # [B*T, C, H*W]
        pooled = (flat * attn).sum(dim=-1)         # [B*T, C]
        return pooled.view(B, T, C)


class TemporalStride(nn.Module):
    """Temporal downsampling via strided depthwise-separable 1D convolution.

    Reduces the frame-to-label ratio for CTC (e.g. 150→75 frames for 10
    glosses: from 15:1 to 7.5:1), improving alignment quality.
    """

    def __init__(self, d_model: int, stride: int = 2) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Sequential(
            # Depthwise: temporal smoothing with stride
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=stride,
                      padding=1, groups=d_model),
            # Pointwise: channel mixing
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Downsample ``[B, T, C]`` → ``[B, T', C]`` and update lengths."""
        out = self.conv(x.transpose(1, 2)).transpose(1, 2)  # [B, T', C]
        out = self.norm(out)
        # Conv1d output length: floor((L + 2*pad - kernel) / stride) + 1
        # With kernel=3, stride=2, pad=1: floor((L-1)/2) + 1 = ceil(L/2)
        new_lengths = (lengths - 1) // self.stride + 1
        return out, new_lengths


class MultiScaleTemporalBlock(nn.Module):
    """Multi-scale temporal convolution capturing motion at different speeds.

    Uses depthwise-separable convolutions at multiple kernel sizes (e.g. 3, 5,
    7) in parallel branches, then fuses them.  This replaces the single-scale
    :class:`TemporalConvBlock` with a richer temporal representation that
    captures both quick finger movements and slow arm gestures.
    """

    def __init__(
        self,
        channels: int,
        kernels: tuple[int, ...] = (3, 5, 7),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                # Depthwise temporal conv at this kernel size
                nn.Conv1d(channels, channels, k, padding=k // 2, groups=channels),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                # Pointwise projection
                nn.Conv1d(channels, channels, 1),
                nn.Dropout(dropout),
            )
            for k in kernels
        ])
        self.fusion = nn.Sequential(
            nn.Linear(channels * len(kernels), channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_t = x.transpose(1, 2)  # [B, C, T]
        branches = [branch(x_t).transpose(1, 2) for branch in self.branches]
        concat = torch.cat(branches, dim=-1)  # [B, T, C*num_branches]
        out = self.fusion(concat)              # [B, T, C]
        return self.norm(residual + out)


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

        # ── Spatial pooling: attention-based (v3) or mean (legacy) ──────────
        if config.use_spatial_attention:
            self.spatial_pool = SpatialAttentionPool(512)
        else:
            self.spatial_pool = None

        self.input_projection = nn.Linear(512, config.d_model)
        self.feature_dropout = nn.Dropout(config.feature_dropout)

        # ── Multi-scale temporal convolution (v3) ──────────────────────────
        if config.multi_scale_kernels:
            self.short_term = MultiScaleTemporalBlock(
                config.d_model, config.multi_scale_kernels, config.dropout,
            )
        else:
            self.short_term = TemporalConvBlock(
                config.d_model, config.temporal_kernel, config.dropout,
            )

        self.visual_classifier = nn.Linear(config.d_model, config.vocab_size + 1)

        # ── Temporal stride reduction (v3) ─────────────────────────────────
        if config.temporal_stride > 1:
            self.temporal_ds = TemporalStride(config.d_model, stride=config.temporal_stride)
        else:
            self.temporal_ds = None

        self.position = PositionalEncoding(config.d_model, dropout=config.dropout)

        # ── Transformer encoder with stochastic depth (DropPath) ───────────
        # Drop rate linearly increases from 0 to drop_path_rate across layers,
        # following the standard DeiT/Swin schedule.
        dpr = torch.linspace(0, config.drop_path_rate, config.num_transformer_layers).tolist()
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.nhead,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(config.num_transformer_layers)
        ])
        self.drop_paths = nn.ModuleList([
            DropPath(dpr[i]) for i in range(config.num_transformer_layers)
        ])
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

        features = self.features(video)  # [B, 512, T, H, W]

        # ── Spatial pooling ────────────────────────────────────────────────
        if self.spatial_pool is not None:
            sequence = self.spatial_pool(features)       # [B, T, 512]
        else:
            sequence = features.mean(dim=(-1, -2)).permute(0, 2, 1)  # legacy

        sequence = self.input_projection(sequence)       # [B, T, d_model]
        sequence = self.feature_dropout(sequence)
        sequence = self.short_term(sequence)

        # Pre-Transformer auxiliary CTC head (visual encoding term).
        # Computed at full temporal resolution before any stride.
        visual_logits = self.visual_classifier(sequence).transpose(0, 1).contiguous()
        # Lengths for the visual encoding CTC loss (full resolution).
        enc_lengths = lengths

        # ── Temporal stride reduction ──────────────────────────────────────
        if self.temporal_ds is not None:
            sequence, lengths = self.temporal_ds(sequence, lengths)

        sequence = self.position(sequence)
        seq_len = sequence.shape[1]
        padding_mask = self._length_mask(lengths, seq_len)

        # Transformer encoder with stochastic depth
        for layer, drop_path in zip(self.transformer_layers, self.drop_paths):
            residual = sequence
            sequence = layer(sequence, src_key_padding_mask=padding_mask)
            sequence = residual + drop_path(sequence - residual)
        sequence = self.output_norm(sequence)
        logits = self.classifier(sequence).transpose(0, 1).contiguous()

        if return_linguistic:
            # Soft gloss embeddings derived from the *strided* alignment logits,
            # so query/memory lengths match the Transformer output.
            gloss_emb = self.gloss_embedding(logits)           # [B, T', d_model]
            # Cross-attend gloss queries against post-Transformer visual memory.
            ling_logits = self.linguistic_decoder(
                gloss_emb,
                sequence,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask,
            )
            if return_aux:
                return logits, lengths, visual_logits, enc_lengths, ling_logits
            return logits, lengths, ling_logits

        if return_aux:
            return logits, lengths, visual_logits, enc_lengths
        return logits, lengths

    def ctc_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        ctc = F.ctc_loss(
            log_probs,
            targets,
            input_lengths.to(dtype=torch.long, device="cpu"),
            target_lengths.to(dtype=torch.long, device="cpu"),
            blank=self.blank_idx,
            zero_infinity=True,
        )
        if label_smoothing > 0:
            # Confidence penalty (Pereyra et al. 2017): penalize low-entropy
            # (overconfident) predictions.  neg_entropy is always ≤ 0, so
            # adding it effectively subtracts entropy from loss → optimizer
            # prefers higher-entropy (less overfit) distributions.
            probs = F.softmax(logits, dim=-1)
            neg_entropy = (probs * log_probs).sum(dim=-1).mean()
            ctc = ctc + label_smoothing * neg_entropy
        return ctc

    def mtc_loss(
        self,
        video: torch.Tensor,
        lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        visual_encoding_weight: float = 1.0,
        visual_alignment_weight: float = 1.0,
        linguistic_ctc_weight: float | None = None,
        label_smoothing: float = 0.0,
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

        alignment_logits, align_lengths, encoding_logits, enc_lengths, linguistic_logits = self(
            video, lengths, return_aux=True, return_linguistic=True
        )
        # Encoding CTC uses full-resolution lengths (before temporal stride).
        encoding_loss = self.ctc_loss(encoding_logits, targets, enc_lengths, target_lengths, label_smoothing=label_smoothing)
        # Alignment and linguistic CTC use strided lengths.
        alignment_loss = self.ctc_loss(alignment_logits, targets, align_lengths, target_lengths, label_smoothing=label_smoothing)
        linguistic_loss = self.ctc_loss(linguistic_logits, targets, align_lengths, target_lengths, label_smoothing=label_smoothing)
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
                return greedy_decode(combined.cpu(), output_lengths.cpu(), blank=self.blank_idx)
            return beam_search_decode(combined.cpu(), output_lengths.cpu(), blank=self.blank_idx, beam_width=beam_width)
        logits, output_lengths = self(video, lengths)
        if beam_width == 1:
            return greedy_decode(logits.cpu(), output_lengths.cpu(), blank=self.blank_idx)
        return beam_search_decode(logits.cpu(), output_lengths.cpu(), blank=self.blank_idx, beam_width=beam_width)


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
