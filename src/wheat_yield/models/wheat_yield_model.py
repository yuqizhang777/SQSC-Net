"""End-to-end shared-backbone gridded wheat-yield model."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn

from .adaptive_fusion import AdaptiveFusion
from .embeddings import PhenologyStageEmbedding, WheatTypeEmbedding
from .informer import InformerEncoder, LSTMEncoder
from .spatial_gat import QualityGatedSpatialGAT
from .static_encoder import StaticFeatureEncoder
from .temporal_pooling import TemporalAttentionPooling
from .yield_heads import DualWheatYieldHeads


def _dimension(input_dims: Mapping[str, int], *names: str, default: int | None = None) -> int:
    for name in names:
        if name in input_dims:
            value = int(input_dims[name])
            if value <= 0:
                raise ValueError(f"input_dims[{name!r}] must be positive")
            return value
    if default is not None:
        return int(default)
    raise KeyError(f"input_dims requires one of: {', '.join(names)}")


def _as_mapping(sample: Any) -> dict[str, Any]:
    if sample is None:
        return {}
    if isinstance(sample, Mapping):
        return dict(sample)
    to_dict = getattr(sample, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if not isinstance(result, Mapping):
            raise TypeError("sample.to_dict() must return a mapping")
        return dict(result)
    as_dict = getattr(sample, "as_dict", None)
    if callable(as_dict):
        result = as_dict()
        if not isinstance(result, Mapping):
            raise TypeError("sample.as_dict() must return a mapping")
        return dict(result)
    tensor_dict = getattr(sample, "tensor_dict", None)
    if callable(tensor_dict):
        result = tensor_dict()
        if not isinstance(result, Mapping):
            raise TypeError("sample.tensor_dict() must return a mapping")
        return dict(result)
    if hasattr(sample, "__dict__"):
        return {
            key: value
            for key, value in vars(sample).items()
            if not key.startswith("_")
        }
    raise TypeError("sample must be a mapping, expose to_dict(), or have public fields")


class WheatYieldModel(nn.Module):
    """Informer/fusion/GAT shared backbone with winter and spring heads.

    Parameters
    ----------
    model_config:
        Either the resolved top-level configuration or its ``model`` section.
    input_dims:
        Supports the public names ``remote_sensing``, ``meteorology``,
        ``static``, ``quality_remote_sensing``, ``quality_meteorology``,
        ``quality_static``, and ``quality_summary`` plus short aliases.
    total_steps:
        Maximum number of relative phenology steps.
    """

    def __init__(
        self,
        model_config: Mapping[str, Any],
        input_dims: Mapping[str, int],
        total_steps: int = 12,
    ) -> None:
        super().__init__()
        if "model" in model_config and isinstance(model_config["model"], Mapping):
            config = dict(model_config["model"])
        else:
            config = dict(model_config)
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.total_steps = int(total_steps)
        self.shared_backbone = bool(config.get("shared_backbone", True))
        self.source_encoder_mode = str(
            config.get("source_encoder_mode", "dual")
        ).lower()
        if self.source_encoder_mode not in {"dual", "joint"}:
            raise ValueError("source_encoder_mode must be 'dual' or 'joint'")
        self.use_lstm_after_informer = bool(
            config.get("use_lstm_after_informer", False)
        )

        d_rs = _dimension(input_dims, "remote_sensing", "rs", "x_rs", "D_rs")
        d_met = _dimension(input_dims, "meteorology", "met", "x_met", "D_met")
        d_static = _dimension(input_dims, "static", "x_static", "D_static")
        d_q_rs = _dimension(
            input_dims,
            "quality_remote_sensing",
            "q_rs",
            "D_q_rs",
            default=3,
        )
        d_q_met = _dimension(
            input_dims,
            "quality_meteorology",
            "q_met",
            "D_q_met",
            default=1,
        )
        d_q_static = _dimension(
            input_dims,
            "quality_static",
            "q_static",
            "D_q_static",
            default=1,
        )
        d_q_summary = _dimension(
            input_dims,
            "quality_summary",
            "q_summary",
            "D_q_summary",
            default=d_q_rs + d_q_met + d_q_static,
        )
        self.input_dims = {
            "remote_sensing": d_rs,
            "meteorology": d_met,
            "static": d_static,
            "quality_remote_sensing": d_q_rs,
            "quality_meteorology": d_q_met,
            "quality_static": d_q_static,
            "quality_summary": d_q_summary,
        }

        d_model = int(config.get("d_model", 64))
        n_heads = int(config.get("n_heads", 4))
        e_layers = int(config.get("e_layers", 2))
        d_ff = int(config.get("d_ff", 128))
        dropout = float(config.get("dropout", 0.1))
        factor = int(config.get("informer_factor", config.get("factor", 3)))
        attention_type = str(config.get("attention_type", "probsparse"))
        use_distillation = bool(config.get("use_distillation", False))
        sequence_backbone = str(config.get("sequence_backbone", "informer")).lower()
        if sequence_backbone not in {"informer", "lstm"}:
            raise ValueError("sequence_backbone must be 'informer' or 'lstm'")
        if self.use_lstm_after_informer and sequence_backbone != "informer":
            raise ValueError(
                "use_lstm_after_informer=true requires sequence_backbone=informer; "
                "use sequence_backbone=lstm for the standalone LSTM baseline"
            )
        if sequence_backbone == "informer":
            encoder_arguments = dict(
                d_model=d_model,
                n_heads=n_heads,
                e_layers=e_layers,
                d_ff=d_ff,
                dropout=dropout,
                factor=factor,
                attention_type=attention_type,
                max_steps=self.total_steps,
                use_distillation=use_distillation,
            )
            encoder_class: type[nn.Module] = InformerEncoder
        else:
            encoder_arguments = dict(
                d_model=d_model,
                e_layers=e_layers,
                dropout=dropout,
                max_steps=self.total_steps,
            )
            encoder_class = LSTMEncoder
        self.sequence_backbone = sequence_backbone
        if self.source_encoder_mode == "dual":
            # Identical architecture, deliberately independent parameters.
            self.remote_sensing_encoder = encoder_class(d_rs, **encoder_arguments)
            self.meteorology_encoder = encoder_class(d_met, **encoder_arguments)
        else:
            # A0 baseline: concatenate dynamic inputs before a single encoder.
            self.joint_dynamic_encoder = encoder_class(
                d_rs + d_met, **encoder_arguments
            )
        if self.use_lstm_after_informer and self.source_encoder_mode == "dual":
            # Optional ablation only: a single recurrent refinement layer is
            # applied after each independent Informer encoder.
            self.remote_sensing_lstm = nn.LSTM(
                d_model, d_model, num_layers=1, batch_first=True
            )
            self.meteorology_lstm = nn.LSTM(
                d_model, d_model, num_layers=1, batch_first=True
            )
        elif self.use_lstm_after_informer:
            self.joint_dynamic_lstm = nn.LSTM(
                d_model, d_model, num_layers=1, batch_first=True
            )
        self.static_encoder = StaticFeatureEncoder(
            d_static, d_model=d_model, dropout=dropout
        )
        self.fusion_stage_embedding = PhenologyStageEmbedding(
            self.total_steps, d_model
        )
        self.fusion_type_embedding = WheatTypeEmbedding(d_model)
        self.fusion = AdaptiveFusion(
            d_model=d_model,
            q_rs_dim=d_q_rs,
            q_met_dim=d_q_met,
            q_static_dim=d_q_static,
            dropout=dropout,
            fusion_mode=str(config.get("fusion_mode", "adaptive")),
            use_importance_gate=bool(config.get("use_importance_gate", True)),
            use_reliability_gate=bool(config.get("use_reliability_gate", True)),
        )
        self.temporal_pooling = TemporalAttentionPooling(
            d_model=d_model, dropout=dropout
        )
        self.spatial = QualityGatedSpatialGAT(
            d_model=d_model,
            q_summary_dim=d_q_summary,
            heads=int(config.get("gat_heads", 4)),
            layers=int(config.get("gat_layers", 2)),
            dropout=dropout,
            mode=str(config.get("gat_mode", "soft")),
            quality_threshold=float(config.get("gat_quality_threshold", 0.6)),
        )
        self.yield_heads = DualWheatYieldHeads(
            d_model=d_model,
            dropout=dropout,
            output_scale_kg_ha=float(config.get("yield_scale_kg_ha", 1.0)),
            initial_yield_kg_ha=(
                None
                if config.get("initial_yield_kg_ha") is None
                else float(config["initial_yield_kg_ha"])
            ),
        )

    @staticmethod
    def _stage_ids(
        stage_id: Tensor | None,
        num_nodes: int,
        steps: int,
        device: torch.device,
    ) -> Tensor:
        if stage_id is None:
            return torch.arange(steps, device=device).unsqueeze(0).expand(num_nodes, -1)
        stage_id = torch.as_tensor(stage_id, device=device)
        if stage_id.ndim == 1 and stage_id.shape[0] == steps:
            return stage_id.unsqueeze(0).expand(num_nodes, -1)
        if stage_id.shape != (num_nodes, steps):
            raise ValueError("stage_id/phenology_step must have shape [T] or [N,T]")
        return stage_id

    @staticmethod
    def _time_average(values: Tensor, time_mask: Tensor) -> Tensor:
        weights = time_mask.to(values).unsqueeze(-1)
        denominator = weights.sum(dim=1).clamp_min(1.0)
        return (values * weights).sum(dim=1) / denominator

    def _quality_features(
        self,
        q_rs: Tensor | None,
        q_met: Tensor | None,
        q_static: Tensor | None,
        time_mask: Tensor,
        reference: Tensor,
        supplied_summary: Tensor | None,
        supplied_local_quality: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        num_nodes, steps = reference.shape[:2]
        if q_rs is None:
            q_rs_work = reference.new_ones(
                num_nodes, steps, self.input_dims["quality_remote_sensing"]
            )
        else:
            q_rs_work = torch.nan_to_num(q_rs.to(reference), nan=0.0).clamp(0.0, 1.0)
        if q_met is None:
            q_met_work = reference.new_ones(
                num_nodes, steps, self.input_dims["quality_meteorology"]
            )
        else:
            q_met_work = torch.nan_to_num(q_met.to(reference), nan=0.0).clamp(0.0, 1.0)
        if q_static is None:
            q_static_work = reference.new_ones(
                num_nodes, self.input_dims["quality_static"]
            )
        else:
            q_static_work = torch.nan_to_num(q_static.to(reference), nan=0.0).clamp(0.0, 1.0)
            if q_static_work.ndim == 3:
                q_static_work = self._time_average(q_static_work, time_mask)

        if supplied_summary is None:
            summary = torch.cat(
                (
                    self._time_average(q_rs_work, time_mask),
                    self._time_average(q_met_work, time_mask),
                    q_static_work,
                ),
                dim=-1,
            )
        else:
            summary = supplied_summary.to(reference)

        if supplied_local_quality is not None:
            local_quality = supplied_local_quality.to(reference).reshape(-1)
        elif supplied_summary is not None:
            # A supplied q_summary follows the documented eight-field
            # convention, including cloud/interpolation as badness fields.
            local_quality = self.spatial._local_quality(summary, None)
        else:
            rs_valid = q_rs_work[..., 0]
            rs_qa = (
                q_rs_work[..., 1]
                if q_rs_work.shape[-1] >= 2
                else torch.ones_like(rs_valid)
            )
            if q_rs_work.shape[-1] >= 5:
                rs_interpolated = q_rs_work[..., 4]
            elif q_rs_work.shape[-1] >= 3:
                rs_interpolated = q_rs_work[..., 2]
            else:
                rs_interpolated = torch.zeros_like(rs_valid)
            rs_quality_steps = rs_valid * rs_qa * (1.0 - rs_interpolated)
            denominator = time_mask.to(reference).sum(dim=1).clamp_min(1.0)
            rs_quality = (
                rs_quality_steps * time_mask.to(reference)
            ).sum(dim=1) / denominator
            met_quality = self._time_average(q_met_work[..., :1], time_mask).squeeze(-1)
            static_quality = q_static_work[..., 0]
            local_quality = torch.stack(
                (rs_quality, met_quality, static_quality), dim=-1
            ).mean(dim=-1)
        return summary, local_quality.clamp(0.0, 1.0)

    @staticmethod
    def _required(name: str, explicit: Tensor | None, values: Mapping[str, Any]) -> Tensor:
        value = explicit if explicit is not None else values.get(name)
        if value is None:
            raise KeyError(f"model input requires {name!r}")
        if not isinstance(value, Tensor):
            value = torch.as_tensor(value)
        return value

    def forward(
        self,
        sample: Any = None,
        *,
        x_rs: Tensor | None = None,
        x_met: Tensor | None = None,
        x_static: Tensor | None = None,
        q_rs: Tensor | None = None,
        q_met: Tensor | None = None,
        q_static: Tensor | None = None,
        time_mask: Tensor | None = None,
        type_id: Tensor | None = None,
        edge_index: Tensor | None = None,
        stage_id: Tensor | None = None,
        q_summary: Tensor | None = None,
        local_quality: Tensor | None = None,
        reliability_priors: Tensor | None = None,
        return_attention_weights: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        values = _as_mapping(sample)
        values.update(extra)
        x_rs = self._required("x_rs", x_rs, values)
        x_met = self._required("x_met", x_met, values)
        x_static = self._required("x_static", x_static, values)
        if x_rs.ndim != 3 or x_met.ndim != 3:
            raise ValueError("x_rs and x_met must have shape [N,T,D]")
        if x_rs.shape[:2] != x_met.shape[:2]:
            raise ValueError("x_rs and x_met must share [N,T]")
        num_nodes, steps = x_rs.shape[:2]
        if steps > self.total_steps:
            raise ValueError(
                f"sequence has {steps} steps but model total_steps={self.total_steps}"
            )
        if x_static.shape[0] != num_nodes:
            raise ValueError("x_static must align with the N dynamic nodes")
        device = x_rs.device
        x_met = x_met.to(device=device)
        x_static = x_static.to(device=device)

        q_rs = q_rs if q_rs is not None else values.get("q_rs")
        q_met = q_met if q_met is not None else values.get("q_met")
        q_static = q_static if q_static is not None else values.get("q_static")
        time_mask = time_mask if time_mask is not None else values.get("time_mask")
        type_id = type_id if type_id is not None else values.get("type_id")
        edge_index = edge_index if edge_index is not None else values.get("edge_index")
        stage_id = stage_id if stage_id is not None else values.get(
            "stage_id", values.get("phenology_step")
        )
        q_summary = q_summary if q_summary is not None else values.get(
            "q_summary", values.get("quality_summary")
        )
        local_quality = (
            local_quality if local_quality is not None else values.get("local_quality")
        )
        reliability_priors = reliability_priors if reliability_priors is not None else values.get("reliability_priors")

        if time_mask is None:
            time_mask = torch.ones(num_nodes, steps, dtype=torch.bool, device=device)
        else:
            time_mask = torch.as_tensor(time_mask, device=device, dtype=torch.bool)
            if time_mask.shape != (num_nodes, steps):
                raise ValueError("time_mask must have shape [N,T]")
        if type_id is None:
            type_id = torch.zeros(num_nodes, dtype=torch.long, device=device)
        else:
            type_id = torch.as_tensor(type_id, device=device, dtype=torch.long)
            if type_id.shape != (num_nodes,):
                raise ValueError("type_id must have shape [N]")
        if not self.shared_backbone and torch.unique(type_id).numel() > 1:
            raise ValueError(
                "shared_backbone=false represents one independently trained wheat-type "
                "model instance and cannot mix winter/spring nodes in one forward pass"
            )
        stage_ids = self._stage_ids(stage_id, num_nodes, steps, device)

        if self.source_encoder_mode == "dual":
            h_rs = self.remote_sensing_encoder(
                x_rs,
                time_mask=time_mask,
                type_id=type_id,
                stage_id=stage_ids,
            )
            h_met = self.meteorology_encoder(
                x_met,
                time_mask=time_mask,
                type_id=type_id,
                stage_id=stage_ids,
            )
        else:
            h_joint = self.joint_dynamic_encoder(
                torch.cat((x_rs, x_met), dim=-1),
                time_mask=time_mask,
                type_id=type_id,
                stage_id=stage_ids,
            )
            # This baseline intentionally has no source-specific dynamic
            # representation.  Keep the stable output API for comparisons.
            h_rs = h_joint
            h_met = h_joint
        if self.use_lstm_after_informer:
            mask_values = time_mask.unsqueeze(-1)
            if self.source_encoder_mode == "dual":
                h_rs, _ = self.remote_sensing_lstm(
                    h_rs.masked_fill(~mask_values, 0.0)
                )
                h_met, _ = self.meteorology_lstm(
                    h_met.masked_fill(~mask_values, 0.0)
                )
            else:
                h_joint, _ = self.joint_dynamic_lstm(
                    h_rs.masked_fill(~mask_values, 0.0)
                )
                h_rs = h_joint
                h_met = h_joint
            h_rs = h_rs.masked_fill(~mask_values, 0.0)
            h_met = h_met.masked_fill(~mask_values, 0.0)
        h_static_node = self.static_encoder(x_static)
        h_static = h_static_node.unsqueeze(1).expand(-1, steps, -1)
        stage_term = self.fusion_stage_embedding(stage_ids)
        type_term = self.fusion_type_embedding(type_id).unsqueeze(1).expand(-1, steps, -1)
        h_fused, fusion_explanations = self.fusion(
            h_rs,
            h_met,
            h_static,
            q_rs=q_rs,
            q_met=q_met,
            q_static=q_static,
            stage_emb=stage_term,
            type_emb=type_term,
            time_mask=time_mask,
            reliability_priors=reliability_priors,
        )
        z_local, temporal_weights = self.temporal_pooling(h_fused, time_mask)
        quality_summary, node_quality = self._quality_features(
            q_rs,
            q_met,
            q_static,
            time_mask,
            h_rs,
            q_summary,
            local_quality,
        )
        if edge_index is None:
            edge_index = torch.empty(2, 0, dtype=torch.long, device=device)
        else:
            edge_index = torch.as_tensor(edge_index, device=device, dtype=torch.long)
        z_final, gat_explanations = self.spatial(
            z_local,
            edge_index,
            q_summary=quality_summary,
            local_quality=node_quality,
            return_attention_weights=return_attention_weights,
        )
        prediction, head_outputs = self.yield_heads(z_final, type_id)
        output: dict[str, Any] = {
            "y_pred_kg_ha": prediction,
            "y_pred": prediction,
            "type_id": type_id,
            "shared_backbone": self.shared_backbone,
            "importance_weights": fusion_explanations["importance_weights"],
            "reliability_scores": fusion_explanations["reliability_scores"],
            "final_source_weights": fusion_explanations["final_source_weights"],
            "source_weights": fusion_explanations["final_source_weights"],
            "temporal_weights": temporal_weights,
            "temporal_attention_weights": temporal_weights,
            "gat_gate": gat_explanations["gat_gate"],
            "local_quality": gat_explanations["local_quality"],
            "gat_attention_weights": gat_explanations["gat_attention_weights"],
            "gat_gate_prior": gat_explanations["gat_gate_prior"],
            "gat_gate_prior_loss": gat_explanations["gat_gate_prior_loss"],
            "h_rs": h_rs,
            "h_met": h_met,
            "h_static": h_static,
            "h_fused": h_fused,
            "z_local": z_local,
            "z_final": z_final,
        }
        output.update(head_outputs)
        return output


__all__ = ["WheatYieldModel"]
