"""Phenology-importance and observation-reliability source fusion."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _masked_source_weights(values: Tensor, time_mask: Tensor | None) -> Tensor:
    weights = torch.softmax(values, dim=-1)
    if time_mask is not None:
        weights = weights * time_mask.to(device=values.device, dtype=values.dtype).unsqueeze(-1)
    return weights


class AdaptiveFusion(nn.Module):
    """Fuse remote sensing, meteorology, and static features at every step.

    Reliability is explicitly anchored to the documented quality priors. A
    small learnable correction can adjust each prior by at most ten percent,
    preventing weak supervision from severing the quality-to-reliability link.
    """

    source_names = ("remote_sensing", "meteorology", "static")

    def __init__(
        self,
        d_model: int = 64,
        q_rs_dim: int = 3,
        q_met_dim: int = 2,
        q_static_dim: int = 1,
        hidden_dim: int | None = None,
        dropout: float = 0.1,
        epsilon: float = 1e-6,
        fusion_mode: str = "adaptive",
        use_importance_gate: bool = True,
        use_reliability_gate: bool = True,
    ) -> None:
        super().__init__()
        if fusion_mode not in {"adaptive", "mean", "concat"}:
            raise ValueError("fusion_mode must be 'adaptive', 'mean', or 'concat'")
        hidden_dim = int(hidden_dim or d_model)
        self.d_model = int(d_model)
        self.quality_dims = (int(q_rs_dim), int(q_met_dim), int(q_static_dim))
        self.epsilon = float(epsilon)
        self.fusion_mode = fusion_mode
        self.use_importance_gate = bool(use_importance_gate)
        self.use_reliability_gate = bool(use_reliability_gate)
        self.importance_network = nn.Sequential(
            nn.Linear(5 * d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.concat_projection = nn.Linear(3 * d_model, d_model)
        self.reliability_corrections = nn.ModuleList()
        for quality_dim in self.quality_dims:
            correction = nn.Sequential(
                nn.Linear(max(1, quality_dim), max(4, hidden_dim // 4)),
                nn.GELU(),
                nn.Linear(max(4, hidden_dim // 4), 1),
            )
            # Start exactly at the rule prior. This also makes the expected
            # reliability monotonicity deterministic in untrained tests.
            nn.init.zeros_(correction[-1].weight)
            nn.init.zeros_(correction[-1].bias)
            self.reliability_corrections.append(correction)

    @staticmethod
    def _context_term(
        value: Tensor | None,
        reference: Tensor,
        *,
        is_type: bool = False,
    ) -> Tensor:
        batch_size, steps, d_model = reference.shape
        if value is None:
            return reference.new_zeros(batch_size, steps, d_model)
        value = value.to(device=reference.device, dtype=reference.dtype)
        if value.ndim == 2 and value.shape == (batch_size, d_model):
            return value.unsqueeze(1).expand(-1, steps, -1)
        if value.ndim == 2 and value.shape == (steps, d_model):
            return value.unsqueeze(0).expand(batch_size, -1, -1)
        if value.shape != (batch_size, steps, d_model):
            label = "type_emb" if is_type else "stage_emb"
            raise ValueError(
                f"{label} must have shape [N,d], [T,d], or [N,T,d_model]"
            )
        return value

    @staticmethod
    def _fit_quality(
        quality: Tensor | None,
        expected_dim: int,
        reference: Tensor,
        *,
        static: bool,
    ) -> Tensor:
        batch_size, steps, _ = reference.shape
        network_dim = max(1, expected_dim)
        if quality is None:
            return reference.new_ones(batch_size, steps, network_dim)
        quality = torch.nan_to_num(
            quality.to(device=reference.device, dtype=reference.dtype),
            nan=0.0,
        ).clamp(0.0, 1.0)
        if static and quality.ndim == 2:
            quality = quality.unsqueeze(1).expand(-1, steps, -1)
        if quality.ndim != 3 or quality.shape[:2] != (batch_size, steps):
            raise ValueError("quality features must align with [N, T]")
        if quality.shape[-1] < network_dim:
            quality = F.pad(quality, (0, network_dim - quality.shape[-1]))
        elif quality.shape[-1] > network_dim:
            quality = quality[..., :network_dim]
        return quality

    @staticmethod
    def _quality_priors(q_rs: Tensor, q_met: Tensor, q_static: Tensor) -> Tensor:
        valid = q_rs[..., 0]
        qa_good = q_rs[..., 1] if q_rs.shape[-1] >= 2 else torch.ones_like(valid)
        if q_rs.shape[-1] >= 5:
            interpolated = q_rs[..., 4]
        elif q_rs.shape[-1] >= 3:
            interpolated = q_rs[..., 2]
        else:
            interpolated = torch.zeros_like(valid)
        remote_sensing = valid * qa_good * (1.0 - interpolated)
        meteorology = q_met[..., 0]
        static = q_static[..., 0]
        return torch.stack((remote_sensing, meteorology, static), dim=-1).clamp(0.0, 1.0)

    def forward(
        self,
        h_rs: Tensor,
        h_met: Tensor,
        h_static: Tensor,
        q_rs: Tensor | None = None,
        q_met: Tensor | None = None,
        q_static: Tensor | None = None,
        stage_emb: Tensor | None = None,
        type_emb: Tensor | None = None,
        time_mask: Tensor | None = None,
        reliability_priors: Tensor | None = None,
        quality: Mapping[str, Tensor] | None = None,
        *,
        return_explanations: bool = True,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        if h_rs.shape != h_met.shape or h_rs.shape != h_static.shape:
            raise ValueError("all source features must have identical [N,T,d_model] shapes")
        if h_rs.ndim != 3 or h_rs.shape[-1] != self.d_model:
            raise ValueError("source features must have shape [N,T,d_model]")
        if quality is not None:
            q_rs = q_rs if q_rs is not None else quality.get("remote_sensing")
            q_met = q_met if q_met is not None else quality.get("meteorology")
            q_static = q_static if q_static is not None else quality.get("static")
        if time_mask is not None and time_mask.shape != h_rs.shape[:2]:
            raise ValueError("time_mask must have shape [N,T]")

        stage_term = self._context_term(stage_emb, h_rs)
        type_term = self._context_term(type_emb, h_rs, is_type=True)
        importance_input = torch.cat(
            (h_rs, h_met, h_static, stage_term, type_term), dim=-1
        )
        importance_logits = self.importance_network(importance_input)
        if not self.use_importance_gate:
            importance_logits = torch.zeros_like(importance_logits)
        importance_weights = _masked_source_weights(importance_logits, time_mask)

        quality_tensors = (
            self._fit_quality(q_rs, self.quality_dims[0], h_rs, static=False),
            self._fit_quality(q_met, self.quality_dims[1], h_rs, static=False),
            self._fit_quality(q_static, self.quality_dims[2], h_rs, static=True),
        )
        if reliability_priors is None:
            priors = self._quality_priors(*quality_tensors)
        else:
            if reliability_priors.shape != (*h_rs.shape[:2], 3):
                raise ValueError("reliability_priors must have shape [N,T,3]")
            priors = reliability_priors.to(h_rs).clamp(0.0, 1.0)

        corrections = torch.cat(
            [
                network(features)
                for network, features in zip(
                    self.reliability_corrections, quality_tensors, strict=True
                )
            ],
            dim=-1,
        )
        correction_factor = 1.0 + 0.1 * torch.tanh(corrections)
        reliability = (priors * correction_factor).clamp(self.epsilon, 1.0)
        if not self.use_reliability_gate:
            reliability = torch.ones_like(reliability)
        if self.fusion_mode in {"mean", "concat"}:
            source_weights = torch.full_like(importance_logits, 1.0 / 3.0)
            if time_mask is not None:
                source_weights = source_weights * time_mask.to(source_weights).unsqueeze(-1)
        else:
            final_logits = importance_logits + torch.log(reliability + self.epsilon)
            source_weights = _masked_source_weights(final_logits, time_mask)
        if self.fusion_mode == "concat":
            fused = self.concat_projection(torch.cat((h_rs, h_met, h_static), dim=-1))
        else:
            stacked_sources = torch.stack((h_rs, h_met, h_static), dim=-2)
            fused = (source_weights.unsqueeze(-1) * stacked_sources).sum(dim=-2)
        if time_mask is not None:
            fused = fused * time_mask.to(fused).unsqueeze(-1)

        explanations = {
            "importance_logits": importance_logits,
            "importance_weights": importance_weights,
            "reliability_scores": reliability,
            "reliability_priors": priors,
            "final_source_weights": source_weights,
        }
        if return_explanations:
            return fused, explanations
        return fused


AdaptiveSourceFusion = AdaptiveFusion
ImportanceReliabilityFusion = AdaptiveFusion

__all__ = [
    "AdaptiveFusion",
    "AdaptiveSourceFusion",
    "ImportanceReliabilityFusion",
]
