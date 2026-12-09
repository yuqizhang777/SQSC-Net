"""Embeddings shared by the encoder-only Informer branches."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class RelativePositionEmbedding(nn.Module):
    """Deterministic sinusoidal embedding for relative phenology positions."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        self.d_model = int(d_model)

    def forward(self, positions: Tensor) -> Tensor:
        if positions.ndim not in (1, 2):
            raise ValueError("positions must have shape [T] or [N, T]")
        positions = positions.to(dtype=torch.float32)
        half = (self.d_model + 1) // 2
        if half == 1:
            frequencies = torch.ones(1, device=positions.device)
        else:
            frequencies = torch.exp(
                torch.arange(half, device=positions.device, dtype=torch.float32)
                * (-math.log(10_000.0) / (half - 1))
            )
        angles = positions.unsqueeze(-1) * frequencies
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return embedding[..., : self.d_model]


class PhenologyStageEmbedding(nn.Module):
    """Learnable embedding of discrete relative phenology-stage identifiers."""

    def __init__(self, num_stages: int, d_model: int) -> None:
        super().__init__()
        if num_stages <= 0:
            raise ValueError("num_stages must be positive")
        self.num_stages = int(num_stages)
        self.embedding = nn.Embedding(self.num_stages, d_model)

    def forward(self, stage_id: Tensor) -> Tensor:
        # Negative stage ids may occur at padded positions. The availability
        # mask is applied by the encoder, so mapping them to zero is harmless.
        stage_id = stage_id.long()
        # Standard data-contract phenology steps are one-based, while internal
        # synthetic/default positions are zero-based. Accept both conventions.
        if stage_id.numel() and bool(
            torch.all((stage_id >= 1) & (stage_id <= self.num_stages))
        ):
            stage_id = stage_id - 1
        return self.embedding(stage_id.clamp(0, self.num_stages - 1))


class WheatTypeEmbedding(nn.Module):
    """Embedding for 0=winter wheat and 1=spring wheat."""

    def __init__(self, d_model: int, num_types: int = 2) -> None:
        super().__init__()
        if num_types < 2:
            raise ValueError("num_types must include winter and spring wheat")
        self.num_types = int(num_types)
        self.embedding = nn.Embedding(self.num_types, d_model)

    def forward(self, type_id: Tensor) -> Tensor:
        if torch.any((type_id < 0) | (type_id >= self.num_types)):
            raise ValueError(f"type_id values must be in [0, {self.num_types - 1}]")
        return self.embedding(type_id.long())


class InformerInputEmbedding(nn.Module):
    """Input projection plus position, phenology-stage, and wheat-type terms."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        max_steps: int,
        dropout: float = 0.1,
        num_wheat_types: int = 2,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position_embedding = RelativePositionEmbedding(d_model)
        self.stage_embedding = PhenologyStageEmbedding(max_steps, d_model)
        self.type_embedding = WheatTypeEmbedding(d_model, num_wheat_types)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _stage_ids(
        stage_id: Tensor | None, batch_size: int, length: int, device: torch.device
    ) -> Tensor:
        if stage_id is None:
            return torch.arange(length, device=device).unsqueeze(0).expand(batch_size, -1)
        stage_id = stage_id.to(device=device)
        if stage_id.ndim == 1 and stage_id.shape[0] == length:
            return stage_id.unsqueeze(0).expand(batch_size, -1)
        if stage_id.shape != (batch_size, length):
            raise ValueError(
                f"stage_id must have shape [{batch_size}, {length}] or [{length}]"
            )
        return stage_id

    def forward(
        self,
        x: Tensor,
        *,
        stage_id: Tensor | None = None,
        type_id: Tensor | None = None,
        position_id: Tensor | None = None,
    ) -> Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape [N, T, D]")
        batch_size, length, _ = x.shape
        device = x.device
        stage_ids = self._stage_ids(stage_id, batch_size, length, device)

        if position_id is None:
            positions = torch.arange(length, device=device)
        else:
            positions = position_id.to(device=device)
            if positions.ndim == 1 and positions.shape[0] != length:
                raise ValueError(f"position_id must have length {length}")
            if positions.ndim == 2 and positions.shape != (batch_size, length):
                raise ValueError(
                    f"position_id must have shape [{batch_size}, {length}] or [{length}]"
                )

        if type_id is None:
            type_id = torch.zeros(batch_size, dtype=torch.long, device=device)
        else:
            type_id = type_id.to(device=device)
        if type_id.ndim == 1:
            if type_id.shape[0] != batch_size:
                raise ValueError(f"type_id must have length {batch_size}")
            type_term = self.type_embedding(type_id).unsqueeze(1)
        elif type_id.shape == (batch_size, length):
            type_term = self.type_embedding(type_id)
        else:
            raise ValueError("type_id must have shape [N] or [N, T]")

        projected = self.input_projection(torch.nan_to_num(x))
        position_term = self.position_embedding(positions).to(projected.dtype)
        if position_term.ndim == 2:
            position_term = position_term.unsqueeze(0)
        stage_term = self.stage_embedding(stage_ids)
        embedded = projected + position_term + stage_term + type_term
        return self.dropout(embedded)


__all__ = [
    "InformerInputEmbedding",
    "PhenologyStageEmbedding",
    "RelativePositionEmbedding",
    "WheatTypeEmbedding",
]
