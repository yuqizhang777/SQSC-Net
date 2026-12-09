"""County area + yield objectives, coupled through predicted physical areas.

No target-based area calibration, no detached weights, no copied county grid
labels, and no third loss on production derived from these same two labels.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def aggregate_joint_predictions(
    prediction: dict, county_index: Tensor, *, counties: int
):
    area = prediction["component_area_ha"]
    y = prediction["component_yield_kg_ha"]
    if area.ndim != 2 or area.shape[1] != 3 or area.shape != y.shape:
        raise ValueError("Three aligned winter/spring/unknown components required")
    county_index = county_index.to(device=area.device, dtype=torch.long)
    if (
        county_index.shape != (len(area),)
        or counties <= 0
        or (county_index < 0).any()
        or (county_index >= counties).any()
    ):
        raise ValueError("Explicit contiguous county index required")
    if (
        not torch.isfinite(area).all()
        or not torch.isfinite(y).all()
        or (area < 0).any()
        or (y < 0).any()
    ):
        raise ValueError("Nonnegative finite predictions required")
    if len(torch.unique(county_index)) != counties:
        raise ValueError("Missing complete county bag")
    component_area = area.new_zeros((counties, 3)).index_add(0, county_index, area)
    component_production = area.new_zeros((counties, 3)).index_add(
        0, county_index, area * y / 1000.0
    )
    total_area = component_area.sum(1)
    total_production = component_production.sum(1)
    return dict(
        area_ha=total_area,
        yield_kg_ha=1000.0 * total_production / total_area.clamp_min(1e-8),
        production_t=total_production,
        component_area_ha=component_area,
        component_production_t=component_production,
        component_yield_kg_ha=1000.0
        * component_production
        / component_area.clamp_min(1e-8),
        unknown_area_ha=component_area[:, 2],
    )


class JointAreaYieldLoss(nn.Module):
    """Normalized RMSE with scale values fitted exclusively on training labels."""

    def __init__(
        self,
        *,
        training_area_scale_ha: float,
        training_yield_scale_kg_ha: float,
        lambda_area: float = 0.5,
        lambda_yield: float = 0.5,
    ):
        super().__init__()
        numbers = torch.tensor(
            [
                training_area_scale_ha,
                training_yield_scale_kg_ha,
                lambda_area,
                lambda_yield,
            ]
        )
        if (
            not torch.isfinite(numbers).all()
            or (numbers[:2] <= 0).any()
            or (numbers[2:] <= 0).any()
        ):
            raise ValueError(
                "Positive finite training-only scales and objective weights required"
            )
        self.register_buffer("area_scale", numbers[0])
        self.register_buffer("yield_scale", numbers[1])
        self.lambda_area, self.lambda_yield = lambda_area, lambda_yield

    @staticmethod
    def _term(pred, target, available, scale):
        target = target.to(pred)
        available = available.to(device=pred.device)
        if (
            target.shape != pred.shape
            or available.shape != pred.shape
            or available.dtype != torch.bool
        ):
            raise ValueError("Aligned explicit label masks required")
        if not torch.isfinite(target[available]).all() or (target[available] < 0).any():
            raise ValueError("Available real labels must be finite and nonnegative")
        if not available.any():
            return pred.sum() * 0.0, 0
        residual = (pred[available] - target[available]) / scale.to(pred)
        return torch.linalg.vector_norm(residual) / available.sum().sqrt(), int(
            available.sum()
        )

    def forward(self, prediction, *, county_index, labels):
        agg = aggregate_joint_predictions(
            prediction, county_index, counties=len(labels["area_ha"])
        )
        la, na = self._term(
            agg["area_ha"], labels["area_ha"], labels["area_available"], self.area_scale
        )
        ly, ny = self._term(
            agg["yield_kg_ha"],
            labels["yield_kg_ha"],
            labels["yield_available"],
            self.yield_scale,
        )
        if not na or not ny:
            raise ValueError(
                "A joint training batch needs area and yield supervision; missing labels are not zero"
            )
        return dict(
            loss=self.lambda_area * la + self.lambda_yield * ly,
            loss_area=la,
            loss_yield=ly,
            labeled_areas=na,
            labeled_yields=ny,
            aggregation=agg,
        )
