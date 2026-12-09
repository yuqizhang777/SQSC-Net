"""Mask-aware temporal attention pooling."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class TemporalAttentionPooling(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim or max(8, d_model // 2))
        self.score = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    @staticmethod
    def _masked_softmax(scores: Tensor, mask: Tensor) -> Tensor:
        floor = torch.finfo(scores.dtype).min
        masked = scores.masked_fill(~mask, floor)
        maximum = masked.amax(dim=-1, keepdim=True)
        exponent = torch.where(mask, torch.exp(masked - maximum), torch.zeros_like(scores))
        denominator = exponent.sum(dim=-1, keepdim=True)
        return torch.where(
            denominator > 0,
            exponent / denominator.clamp_min(1e-12),
            exponent,
        )

    def forward(
        self,
        hidden: Tensor,
        time_mask: Tensor | None = None,
        *,
        return_weights: bool = True,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if hidden.ndim != 3:
            raise ValueError("hidden must have shape [N,T,d_model]")
        batch_size, steps, _ = hidden.shape
        if time_mask is None:
            valid = torch.ones(batch_size, steps, dtype=torch.bool, device=hidden.device)
        else:
            if time_mask.shape != (batch_size, steps):
                raise ValueError("time_mask must have shape [N,T]")
            valid = time_mask.to(device=hidden.device, dtype=torch.bool)
        scores = self.score(hidden).squeeze(-1)
        weights = self._masked_softmax(scores, valid)
        pooled = torch.sum(weights.unsqueeze(-1) * hidden, dim=1)
        if return_weights:
            return pooled, weights
        return pooled


TemporalPooling = TemporalAttentionPooling

__all__ = ["TemporalAttentionPooling", "TemporalPooling"]
