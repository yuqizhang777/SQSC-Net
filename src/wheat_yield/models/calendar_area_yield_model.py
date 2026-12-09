"""Calendar-specific model using unchanged Informer/fusion/GAT primitives."""

import math
import torch
from torch import nn
from .wheat_yield_model import WheatYieldModel
from .yield_heads import YieldHead

DIMS = dict(
    remote_sensing=9,
    meteorology=7,
    static=8,
    quality_remote_sensing=24,
    quality_meteorology=1,
    quality_static=1,
    quality_summary=7,
)


class CalendarBackbone(WheatYieldModel):
    def __init__(self, config):
        super().__init__(config, DIMS, total_steps=12)
        if (
            self.source_encoder_mode != "dual"
            or self.sequence_backbone != "informer"
            or self.use_lstm_after_informer
        ):
            raise ValueError("Calendar first trial retains the dual Informer backbone")
        width = self.remote_sensing_encoder.d_model
        self.calendar_projection = nn.Linear(4, width, bias=False)

    def _encode(self, encoder, x, mask, typ, step, calendar):
        # Date information enters BEFORE self-attention, while RS9/MET7 stay fixed.
        hidden = encoder.embedding(
            x, stage_id=step, type_id=typ
        ) + self.calendar_projection(calendar)
        hidden = hidden.masked_fill(~mask[..., None], 0)
        for layer in encoder.layers:
            hidden, _ = layer(hidden, mask)
        return encoder.final_norm(hidden).masked_fill(~mask[..., None], 0)

    def forward(self, sample):
        x = sample
        mask = x["time_mask"]
        typ = x["type_id"]
        step = x["stage_id"]
        time = x["calendar_features"].masked_fill(~mask[..., None], 0)
        rs = self._encode(
            self.remote_sensing_encoder,
            x["x_rs"].masked_fill(~mask[..., None], 0),
            mask,
            typ,
            step,
            time,
        )
        met = self._encode(
            self.meteorology_encoder,
            x["x_met"].masked_fill(~mask[..., None], 0),
            mask,
            typ,
            step,
            time,
        )
        static = self.static_encoder(x["x_static"])
        fused, fe = self.fusion(
            rs,
            met,
            static[:, None, :].expand(-1, 12, -1),
            q_rs=x["q_rs"].masked_fill(~mask[..., None], 0),
            q_met=x["q_met"].masked_fill(~mask[..., None], 0),
            q_static=x["q_static"],
            stage_emb=self.fusion_stage_embedding(step)
            + self.calendar_projection(time),
            type_emb=self.fusion_type_embedding(typ)[:, None, :].expand(-1, 12, -1),
            time_mask=mask,
            reliability_priors=x["reliability_priors"].masked_fill(~mask[..., None], 0),
        )
        local, weights = self.temporal_pooling(fused, mask)
        # No visible spring observations is NOT zero crop or an invented date.
        # Use available static context, retaining the all-false temporal mask.
        local = torch.where(mask.any(1)[:, None], local, static)
        final, ge = self.spatial(
            local,
            x["edge_index"],
            q_summary=x["q_summary"],
            local_quality=x["local_quality"],
        )
        pred, heads = self.yield_heads(final, typ)
        return dict(
            y_pred_kg_ha=pred,
            z_final=final,
            z_local=local,
            temporal_weights=weights,
            static_only_view=~mask.any(1),
            **fe,
            **ge,
            **heads,
        )


class CalendarAreaYieldModel(nn.Module):
    def __init__(self, config, variant="typed"):
        super().__init__()
        if variant not in ["typed", "total"]:
            raise ValueError("Unplanned model variant")
        self.variant = variant
        c = dict(config.get("model", config))
        c.setdefault("yield_scale_kg_ha", 1000.0)
        self.backbone = CalendarBackbone(c)
        width = int(c.get("d_model", 64))
        initial = float(c.get("initial_wheat_fraction", 0.1))
        if not 0 < initial < 1:
            raise ValueError("Initial area fraction must be bounded")
        self.area_head = nn.Linear(width, 1)
        nn.init.zeros_(self.area_head.weight)
        nn.init.constant_(self.area_head.bias, math.log(initial / (1 - initial)))
        self.unknown_yield_head = YieldHead(
            width,
            dropout=float(c.get("dropout", 0.1)),
            output_scale_kg_ha=float(c["yield_scale_kg_ha"]),
            initial_yield_kg_ha=c.get("initial_yield_kg_ha"),
        )
        if variant == "total":
            self.backbone.yield_heads.requires_grad_(False)

    def forward(self, sample):
        rs = sample["x_rs"]
        n = len(rs)
        if (
            n == 0
            or rs.shape[1:] != (2, 12, 9)
            or sample["x_met"].shape != (n, 2, 12, 7)
        ):
            raise ValueError("Fixed calendar12-bin paired inputs required")
        view = {}
        for k in [
            "x_rs",
            "x_met",
            "q_rs",
            "q_met",
            "time_mask",
            "stage_id",
            "reliability_priors",
            "calendar_features",
        ]:
            v = sample[k]
            if v.shape[:3] != (n, 2, 12):
                raise ValueError("Wrong calendar layout: " + k)
            view[k] = v.reshape(n * 2, 12, *v.shape[3:])
        for k in ["x_static", "q_static", "q_summary", "local_quality"]:
            v = sample[k]
            if v.shape[:2] != (n, 2):
                raise ValueError("Wrong seasonal layout: " + k)
            view[k] = v.reshape(n * 2, *v.shape[2:])
        if (
            view["q_summary"].shape != (n * 2, 7)
            or view["calendar_features"].shape[-1] != 4
        ):
            raise ValueError("Wrong calendar quality/date contract")
        for k, v in view.items():
            if v.is_floating_point() and not torch.isfinite(v).all():
                raise ValueError("Nonfinite model input: " + k)
        edge = sample["edge_index"]
        if (
            edge.ndim != 2
            or edge.shape[0] != 2
            or (edge.numel() and ((edge < 0).any() or (edge >= n).any()))
        ):
            raise ValueError("Invalid graph")
        if edge.numel() and (
            torch.any(
                sample["county_index"][edge[0]] != sample["county_index"][edge[1]]
            )
            or torch.any(
                sample["cutoff_ordinal"][edge[0]] != sample["cutoff_ordinal"][edge[1]]
            )
        ):
            raise ValueError("Graph crosses county or issue date")
        view["edge_index"] = torch.cat((2 * edge, 2 * edge + 1), 1)
        view["type_id"] = torch.arange(2, device=rs.device).repeat(n)
        if self.variant == "total":
            view["q_summary"] = view["q_summary"].clone()
            view["q_summary"][:, 5] = 0
            good = view["q_summary"].clone()
            good[:, 2:4] = 1 - good[:, 2:4]
            view["local_quality"] = good[:, [0, 1, 2, 3, 4, 6]].mean(-1)
        area = sample["intersection_area_ha"].to(rs)
        fractions = sample["type_fractions"].to(rs)
        if area.shape != (n,) or not torch.isfinite(area).all() or (area <= 0).any():
            raise ValueError("Actual positive land area required")
        if self.variant == "total":
            fractions = rs.new_zeros((n, 3))
            fractions[:, 2] = 1
        if (
            fractions.shape != (n, 3)
            or fractions.requires_grad
            or not torch.isfinite(fractions).all()
            or ((fractions < 0) | (fractions > 1)).any()
            or not torch.allclose(
                fractions.sum(1), torch.ones_like(area), atol=1e-6, rtol=0
            )
        ):
            raise ValueError("Frozen admitted type fractions required")
        out = self.backbone(view)
        hidden = out["z_final"].reshape(n, 2, -1).mean(1)
        fraction = torch.sigmoid(self.area_head(hidden).squeeze(-1))
        total_area = fraction * area
        component_area = total_area[:, None] * fractions
        yields = torch.cat(
            (
                out["y_pred_kg_ha"].reshape(n, 2),
                self.unknown_yield_head(hidden)[:, None],
            ),
            1,
        )
        return dict(
            total_fraction=fraction,
            total_area_ha=total_area,
            component_area_ha=component_area,
            component_yield_kg_ha=yields,
            grid_production_t=(component_area * yields).sum(1) / 1000,
            grid_yield_kg_ha=(fractions * yields).sum(1),
            unknown_fraction=fractions[:, 2],
            unknown_area_ha=component_area[:, 2],
            z_final=hidden,
            backbone_output=out,
            type_resolved_outputs_valid=self.variant == "typed",
        )
