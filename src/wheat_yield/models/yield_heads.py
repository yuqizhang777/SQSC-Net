"""Shared-backbone winter/spring wheat yield heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class YieldHead(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
        output_scale_kg_ha: float = 1.0,
        initial_yield_kg_ha: float | None = None,
    ) -> None:
        super().__init__()
        if output_scale_kg_ha <= 0:
            raise ValueError("output_scale_kg_ha must be positive")
        if initial_yield_kg_ha is not None and initial_yield_kg_ha < 0:
            raise ValueError("initial_yield_kg_ha must be nonnegative")
        hidden_dim = int(hidden_dim or d_model)
        self.output_scale_kg_ha = float(output_scale_kg_ha)
        self.network = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        if initial_yield_kg_ha is not None:
            ratio = max(float(initial_yield_kg_ha) / self.output_scale_kg_ha, 1e-6)
            inverse_softplus = ratio if ratio > 20 else torch.log(torch.expm1(torch.tensor(ratio))).item()
            nn.init.constant_(self.network[-1].bias, inverse_softplus)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.output_scale_kg_ha * F.softplus(
            self.network(hidden).squeeze(-1)
        )


class WinterYieldHead(YieldHead):
    pass


class SpringYieldHead(YieldHead):
    pass


class DualWheatYieldHeads(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
        output_scale_kg_ha: float = 1.0,
        initial_yield_kg_ha: float | None = None,
    ) -> None:
        super().__init__()
        self.winter = WinterYieldHead(
            d_model,
            hidden_dim,
            dropout,
            output_scale_kg_ha,
            initial_yield_kg_ha,
        )
        self.spring = SpringYieldHead(
            d_model,
            hidden_dim,
            dropout,
            output_scale_kg_ha,
            initial_yield_kg_ha,
        )

    def forward(self, hidden: Tensor, type_id: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if hidden.ndim != 2:
            raise ValueError("hidden must have shape [N,d_model]")
        if type_id.shape != (hidden.shape[0],):
            raise ValueError("type_id must have shape [N]")
        if torch.any((type_id != 0) & (type_id != 1)):
            raise ValueError("type_id must use 0=winter and 1=spring")
        winter = self.winter(hidden)
        spring = self.spring(hidden)
        selected = torch.where(type_id.to(hidden.device).bool(), spring, winter)
        return selected, {
            "winter_head_prediction_kg_ha": winter,
            "spring_head_prediction_kg_ha": spring,
        }


__all__ = [
    "DualWheatYieldHeads",
    "SpringYieldHead",
    "WinterYieldHead",
    "YieldHead",
]
