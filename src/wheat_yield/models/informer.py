"""Encoder-only Informer with selectable ProbSparse or full attention.

The ProbSparse path follows the defining Informer operation: it estimates a
query sparsity score from sampled keys, computes full key attention only for
the top queries, and initializes all other query contexts from the masked mean
value. It is therefore not a renamed ``nn.TransformerEncoder``.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .embeddings import InformerInputEmbedding


def _valid_mask(
    time_mask: Tensor | None,
    batch_size: int,
    length: int,
    device: torch.device,
) -> Tensor:
    if time_mask is None:
        return torch.ones(batch_size, length, dtype=torch.bool, device=device)
    if time_mask.shape != (batch_size, length):
        raise ValueError(f"time_mask must have shape [{batch_size}, {length}]")
    return time_mask.to(device=device, dtype=torch.bool)


def _masked_softmax(scores: Tensor, key_valid: Tensor) -> Tensor:
    """Stable key-masked softmax, including the all-masked case."""

    mask = key_valid[:, None, None, :]
    floor = torch.finfo(scores.dtype).min
    masked = scores.masked_fill(~mask, floor)
    maximum = masked.amax(dim=-1, keepdim=True)
    exponent = torch.where(mask, torch.exp(masked - maximum), torch.zeros_like(scores))
    denominator = exponent.sum(dim=-1, keepdim=True)
    return torch.where(denominator > 0, exponent / denominator.clamp_min(1e-12), exponent)


class _ProjectedMultiheadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.q_projection = nn.Linear(d_model, d_model, bias=bias)
        self.k_projection = nn.Linear(d_model, d_model, bias=bias)
        self.v_projection = nn.Linear(d_model, d_model, bias=bias)
        self.out_projection = nn.Linear(d_model, d_model, bias=bias)
        self.attention_dropout = nn.Dropout(dropout)

    def _project(self, x: Tensor, projection: nn.Linear) -> Tensor:
        batch_size, length, _ = x.shape
        return (
            projection(x)
            .view(batch_size, length, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

    def _finish(self, context: Tensor, query_valid: Tensor) -> Tensor:
        batch_size, _, length, _ = context.shape
        context = context.transpose(1, 2).contiguous().view(batch_size, length, self.d_model)
        output = self.out_projection(context)
        return output * query_valid.unsqueeze(-1).to(output.dtype)


class FullAttention(_ProjectedMultiheadAttention):
    """Full multi-head self-attention used as an explicit control path."""

    def forward(self, x: Tensor, time_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape [N, T, d_model]")
        batch_size, length, _ = x.shape
        valid = _valid_mask(time_mask, batch_size, length, x.device)
        query = self._project(x, self.q_projection)
        key = self._project(x, self.k_projection)
        value = self._project(x, self.v_projection)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention = _masked_softmax(scores, valid)
        attention = attention * valid[:, None, :, None].to(attention.dtype)
        context = torch.matmul(self.attention_dropout(attention), value)
        return self._finish(context, valid), attention


class ProbSparseAttention(_ProjectedMultiheadAttention):
    """Minimal deterministic ProbSparse multi-head self-attention.

    Key sampling is deterministic so evaluation and tests are reproducible.
    It still samples a strict subset when the sequence is long enough and only
    updates the highest-sparsity query contexts using all keys.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        factor: int = 3,
        dropout: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__(d_model, n_heads, dropout=dropout, bias=bias)
        if factor <= 0:
            raise ValueError("factor must be positive")
        self.factor = int(factor)

    def _sample_indices(self, query_length: int, key_length: int, device: torch.device) -> Tensor:
        sample_count = min(
            key_length,
            max(1, self.factor * math.ceil(math.log(key_length + 1))),
        )
        base = torch.linspace(
            0, key_length - 1, sample_count, device=device
        ).round().long()
        offsets = torch.arange(query_length, device=device).unsqueeze(1)
        return (base.unsqueeze(0) + offsets) % key_length

    def forward(self, x: Tensor, time_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if x.ndim != 3:
            raise ValueError("x must have shape [N, T, d_model]")
        batch_size, length, _ = x.shape
        if length == 0:
            raise ValueError("ProbSparse attention does not accept an empty sequence")
        valid = _valid_mask(time_mask, batch_size, length, x.device)
        query = self._project(x, self.q_projection)
        key = self._project(x, self.k_projection)
        value = self._project(x, self.v_projection)

        sampled_indices = self._sample_indices(length, length, x.device)
        sampled_keys = key[:, :, sampled_indices, :]
        sampled_scores = torch.einsum("bhqd,bhqsd->bhqs", query, sampled_keys) * self.scale
        sampled_valid = valid[:, sampled_indices].unsqueeze(1)
        floor = torch.finfo(sampled_scores.dtype).min
        masked_sample = sampled_scores.masked_fill(~sampled_valid, floor)
        sample_count = sampled_valid.sum(dim=-1).clamp_min(1)
        sample_mean = torch.where(
            sampled_valid,
            sampled_scores,
            torch.zeros_like(sampled_scores),
        ).sum(dim=-1) / sample_count
        sample_max = masked_sample.amax(dim=-1)
        sparsity = sample_max - sample_mean
        sparsity = sparsity.masked_fill(~valid[:, None, :], floor)

        top_query_count = min(
            length,
            max(1, self.factor * math.ceil(math.log(length + 1))),
        )
        top_indices = torch.topk(sparsity, top_query_count, dim=-1).indices
        top_query = torch.gather(
            query,
            2,
            top_indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
        )
        top_scores = torch.matmul(top_query, key.transpose(-2, -1)) * self.scale
        top_attention = _masked_softmax(top_scores, valid)
        top_context = torch.matmul(self.attention_dropout(top_attention), value)

        valid_value = valid[:, None, :, None].to(value.dtype)
        valid_count = valid.sum(dim=-1).clamp_min(1).to(value.dtype)
        mean_context = (value * valid_value).sum(dim=2) / valid_count[:, None, None]
        context = mean_context.unsqueeze(2).expand(-1, -1, length, -1).clone()
        # CUDA autocast may accumulate the masked mean in fp32 while the
        # selected-query matmul remains fp16. ``scatter`` requires an exact
        # dtype match, so make the assignment explicit without disabling AMP.
        top_context = top_context.to(dtype=context.dtype)
        context.scatter_(
            2,
            top_indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim),
            top_context,
        )

        base_attention = valid.to(value.dtype)
        base_attention = base_attention / valid_count.unsqueeze(-1)
        attention = base_attention[:, None, None, :].expand(
            batch_size, self.n_heads, length, length
        ).clone()
        top_attention = top_attention.to(dtype=attention.dtype)
        attention.scatter_(
            2,
            top_indices.unsqueeze(-1).expand(-1, -1, -1, length),
            top_attention,
        )
        query_valid = valid[:, None, :, None].to(value.dtype)
        context = context * query_valid
        attention = attention * query_valid
        return self._finish(context, valid), attention


class InformerEncoderLayer(nn.Module):
    """One residual ProbSparse/full attention and feed-forward encoder block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        factor: int,
        attention_type: Literal["probsparse", "full"],
    ) -> None:
        super().__init__()
        if attention_type == "probsparse":
            self.self_attention: nn.Module = ProbSparseAttention(
                d_model, n_heads, factor=factor, dropout=dropout
            )
        elif attention_type == "full":
            self.self_attention = FullAttention(d_model, n_heads, dropout=dropout)
        else:
            raise ValueError("attention_type must be 'probsparse' or 'full'")
        self.norm_attention = nn.LayerNorm(d_model)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff_in = nn.Linear(d_model, d_ff)
        self.ff_out = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, time_mask: Tensor | None) -> tuple[Tensor, Tensor]:
        valid = _valid_mask(time_mask, x.shape[0], x.shape[1], x.device)
        availability = valid.unsqueeze(-1).to(x.dtype)
        x = x * availability
        attention_output, attention = self.self_attention(
            self.norm_attention(x), time_mask=valid
        )
        x = (x + self.dropout(attention_output)) * availability
        ff = self.ff_out(self.dropout(F.gelu(self.ff_in(self.norm_ff(x)))))
        x = (x + self.dropout(ff)) * availability
        return x, attention


class InformerEncoder(nn.Module):
    """Encoder-only Informer that preserves ``T`` and availability masks."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        factor: int = 3,
        attention_type: Literal["probsparse", "full"] = "probsparse",
        max_steps: int = 64,
        num_wheat_types: int = 2,
        use_distillation: bool = False,
    ) -> None:
        super().__init__()
        if e_layers <= 0:
            raise ValueError("e_layers must be positive")
        if use_distillation:
            raise ValueError(
                "V1 disables Informer distillation because downstream fusion must preserve T"
            )
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.attention_type = attention_type
        self.embedding = InformerInputEmbedding(
            input_dim=input_dim,
            d_model=d_model,
            max_steps=max_steps,
            dropout=dropout,
            num_wheat_types=num_wheat_types,
        )
        self.layers = nn.ModuleList(
            InformerEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                dropout=dropout,
                factor=factor,
                attention_type=attention_type,
            )
            for _ in range(e_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: Tensor,
        time_mask: Tensor | None = None,
        type_id: Tensor | None = None,
        stage_id: Tensor | None = None,
        position_id: Tensor | None = None,
        *,
        return_attention: bool = False,
        return_attentions: bool | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        if x.ndim != 3:
            raise ValueError("x must have shape [N, T, D_source]")
        if x.shape[-1] != self.input_dim:
            raise ValueError(
                f"expected input feature dimension {self.input_dim}, got {x.shape[-1]}"
            )
        if return_attentions is not None:
            return_attention = return_attentions
        valid = _valid_mask(time_mask, x.shape[0], x.shape[1], x.device)
        hidden = self.embedding(
            x,
            stage_id=stage_id,
            type_id=type_id,
            position_id=position_id,
        )
        hidden = hidden * valid.unsqueeze(-1).to(hidden.dtype)
        attentions: list[Tensor] = []
        for layer in self.layers:
            hidden, attention = layer(hidden, valid)
            if return_attention:
                attentions.append(attention)
        hidden = self.final_norm(hidden) * valid.unsqueeze(-1).to(hidden.dtype)
        if return_attention:
            return hidden, attentions
        return hidden


class LSTMEncoder(nn.Module):
    """Unidirectional, mask-aware LSTM sequence baseline preserving ``T``."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        e_layers: int = 2,
        dropout: float = 0.1,
        max_steps: int = 64,
        num_wheat_types: int = 2,
    ) -> None:
        super().__init__()
        if e_layers <= 0:
            raise ValueError("e_layers must be positive")
        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.embedding = InformerInputEmbedding(
            input_dim=input_dim,
            d_model=d_model,
            max_steps=max_steps,
            dropout=dropout,
            num_wheat_types=num_wheat_types,
        )
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=e_layers,
            batch_first=True,
            dropout=dropout if e_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: Tensor,
        time_mask: Tensor | None = None,
        type_id: Tensor | None = None,
        stage_id: Tensor | None = None,
        position_id: Tensor | None = None,
        *,
        return_attention: bool = False,
        return_attentions: bool | None = None,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        if x.ndim != 3 or x.shape[-1] != self.input_dim:
            raise ValueError(f"x must have shape [N,T,{self.input_dim}]")
        if return_attentions is not None:
            return_attention = return_attentions
        valid = _valid_mask(time_mask, x.shape[0], x.shape[1], x.device)
        hidden = self.embedding(
            x,
            stage_id=stage_id,
            type_id=type_id,
            position_id=position_id,
        )
        hidden = hidden * valid.unsqueeze(-1).to(hidden.dtype)
        hidden, _ = self.lstm(hidden)
        hidden = self.final_norm(self.output_dropout(hidden))
        hidden = hidden * valid.unsqueeze(-1).to(hidden.dtype)
        if return_attention:
            return hidden, []
        return hidden


# Explicit name used by some callers and documentation.
EncoderOnlyInformer = InformerEncoder
ProbAttention = ProbSparseAttention
ProbSparseMultiheadAttention = ProbSparseAttention
FullMultiheadAttention = FullAttention


__all__ = [
    "EncoderOnlyInformer",
    "FullAttention",
    "FullMultiheadAttention",
    "InformerEncoder",
    "InformerEncoderLayer",
    "LSTMEncoder",
    "ProbAttention",
    "ProbSparseAttention",
    "ProbSparseMultiheadAttention",
]
