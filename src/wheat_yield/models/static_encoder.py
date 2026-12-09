"""Static soil/topography feature encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class StaticFeatureEncoder(nn.Module):
    """``Linear -> LayerNorm -> GELU -> Dropout -> Linear`` encoder."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        hidden_dim = int(hidden_dim or d_model)
        self.input_dim = int(input_dim)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output_projection = nn.Linear(hidden_dim, d_model)

    def forward(self, x_static: Tensor) -> Tensor:
        if x_static.ndim != 2:
            raise ValueError("x_static must have shape [N, D_static]")
        if x_static.shape[-1] != self.input_dim:
            raise ValueError(
                f"expected static feature dimension {self.input_dim}, got {x_static.shape[-1]}"
            )
        hidden = self.input_projection(torch.nan_to_num(x_static))
        hidden = self.dropout(F.gelu(self.norm(hidden)))
        return self.output_projection(hidden)

    def broadcast(self, x_static: Tensor, steps: int) -> Tensor:
        if steps <= 0:
            raise ValueError("steps must be positive")
        return self.forward(x_static).unsqueeze(1).expand(-1, steps, -1)


StaticEncoder = StaticFeatureEncoder

__all__ = ["StaticEncoder", "StaticFeatureEncoder"]
