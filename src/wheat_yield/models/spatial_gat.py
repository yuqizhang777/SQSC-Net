"""Pure-PyTorch GATv2 fallback and observation-quality gating."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


GATMode = Literal["none", "full", "hard", "soft"]


def _add_missing_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    if num_nodes == 0:
        return edge_index
    source, target = edge_index
    present = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
    self_nodes = source[source == target]
    if self_nodes.numel():
        present[self_nodes] = True
    missing = torch.arange(num_nodes, device=edge_index.device)[~present]
    if missing.numel() == 0:
        return edge_index
    loops = torch.stack((missing, missing), dim=0)
    return torch.cat((edge_index, loops), dim=1)


def _segment_softmax(logits: Tensor, target: Tensor, num_nodes: int) -> Tensor:
    """Softmax over incoming edges for each target node and head."""

    if logits.numel() == 0:
        return logits
    heads = logits.shape[1]
    index = target.unsqueeze(-1).expand(-1, heads)
    maximum = logits.new_full((num_nodes, heads), -torch.inf)
    maximum.scatter_reduce_(0, index, logits, reduce="amax", include_self=True)
    exponent = torch.exp(logits - maximum[target])
    denominator = logits.new_zeros((num_nodes, heads))
    denominator.index_add_(0, target, exponent)
    return exponent / denominator[target].clamp_min(1e-12)


class GATv2Layer(nn.Module):
    """Multi-head GATv2 convolution without external graph packages.

    ``out_channels`` denotes the total concatenated output dimension.
    Incoming neighbors are normalized independently for every target node.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        heads: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
        add_self_loops: bool = True,
    ) -> None:
        super().__init__()
        out_channels = int(out_channels or in_channels)
        if out_channels % heads != 0:
            raise ValueError("out_channels must be divisible by heads")
        self.in_channels = int(in_channels)
        self.out_channels = out_channels
        self.heads = int(heads)
        self.head_dim = out_channels // heads
        self.negative_slope = float(negative_slope)
        self.add_self_loops = bool(add_self_loops)
        self.source_projection = nn.Linear(in_channels, out_channels, bias=False)
        self.target_projection = nn.Linear(in_channels, out_channels, bias=False)
        self.attention_vector = nn.Parameter(torch.empty(heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.attention_dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attention_vector)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        *,
        return_attention_weights: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        if x.ndim != 2 or x.shape[-1] != self.in_channels:
            raise ValueError(f"x must have shape [N, {self.in_channels}]")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        num_nodes = x.shape[0]
        edge_index = edge_index.to(device=x.device, dtype=torch.long)
        if edge_index.numel() and (
            int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
        ):
            raise ValueError("edge_index contains a node outside [0, N)")
        if self.add_self_loops:
            edge_index = _add_missing_self_loops(edge_index, num_nodes)

        source, target = edge_index
        source_hidden = self.source_projection(x).view(
            num_nodes, self.heads, self.head_dim
        )
        target_hidden = self.target_projection(x).view(
            num_nodes, self.heads, self.head_dim
        )
        pair_hidden = F.leaky_relu(
            source_hidden[source] + target_hidden[target],
            negative_slope=self.negative_slope,
        )
        logits = (pair_hidden * self.attention_vector).sum(dim=-1)
        attention = _segment_softmax(logits, target, num_nodes)
        dropped_attention = self.attention_dropout(attention)
        messages = source_hidden[source] * dropped_attention.unsqueeze(-1)
        output = x.new_zeros((num_nodes, self.heads, self.head_dim))
        output.index_add_(0, target, messages)
        output = output.reshape(num_nodes, self.out_channels) + self.bias
        if return_attention_weights:
            return output, (edge_index, attention)
        return output


class GATv2Network(nn.Module):
    """Residual, normalized stack of fallback GATv2 layers."""

    def __init__(
        self,
        d_model: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if layers <= 0:
            raise ValueError("layers must be positive")
        self.layers = nn.ModuleList(
            GATv2Layer(d_model, d_model, heads=heads, dropout=dropout)
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        *,
        return_attention_weights: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor] | None]:
        hidden = x
        final_attention: tuple[Tensor, Tensor] | None = None
        for layer, norm in zip(self.layers, self.norms, strict=True):
            update, final_attention = layer(
                hidden, edge_index, return_attention_weights=True
            )
            hidden = norm(hidden + self.dropout(F.gelu(update)))
        if return_attention_weights:
            return hidden, final_attention
        return hidden


class QualityGatedSpatialGAT(nn.Module):
    """No/full/hard/soft spatial GAT modes anchored to local quality."""

    def __init__(
        self,
        d_model: int = 64,
        q_summary_dim: int = 8,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        mode: GATMode = "soft",
        quality_threshold: float = 0.6,
        epsilon: float = 1e-5,
    ) -> None:
        super().__init__()
        if mode not in {"none", "full", "hard", "soft"}:
            raise ValueError("mode must be one of none/full/hard/soft")
        if not 0.0 <= quality_threshold <= 1.0:
            raise ValueError("quality_threshold must be in [0,1]")
        self.mode: GATMode = mode
        self.q_summary_dim = max(1, int(q_summary_dim))
        self.quality_threshold = float(quality_threshold)
        self.epsilon = float(epsilon)
        self.gat = GATv2Network(
            d_model=d_model, heads=heads, layers=layers, dropout=dropout
        )
        gate_hidden = max(8, d_model // 4)
        self.gate_correction = nn.Sequential(
            nn.Linear(self.q_summary_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        nn.init.zeros_(self.gate_correction[-1].weight)
        nn.init.zeros_(self.gate_correction[-1].bias)

    def _summary(
        self,
        q_summary: Tensor | None,
        local_quality: Tensor | None,
        reference: Tensor,
    ) -> Tensor:
        num_nodes = reference.shape[0]
        if q_summary is None:
            base = (
                local_quality.reshape(num_nodes, 1).to(reference)
                if local_quality is not None
                else reference.new_ones(num_nodes, 1)
            )
        else:
            if q_summary.ndim != 2 or q_summary.shape[0] != num_nodes:
                raise ValueError("q_summary must have shape [N,D_q_summary]")
            base = torch.nan_to_num(q_summary.to(reference), nan=0.0).clamp(0.0, 1.0)
        if base.shape[-1] < self.q_summary_dim:
            base = F.pad(base, (0, self.q_summary_dim - base.shape[-1]))
        elif base.shape[-1] > self.q_summary_dim:
            base = base[..., : self.q_summary_dim]
        return base

    @staticmethod
    def _local_quality(summary: Tensor, supplied: Tensor | None) -> Tensor:
        if supplied is not None:
            quality = supplied.to(summary).reshape(-1)
            if quality.shape[0] != summary.shape[0]:
                raise ValueError("local_quality must have shape [N] or [N,1]")
            return quality.clamp(0.0, 1.0)
        # q_summary convention:
        # [rs_valid, rs_qa_good, cloud, interpolated, met_valid,
        #  phenology_confidence, wheat_class_confidence, static_valid].
        # Cloud and interpolation are badness fields and must be inverted
        # before combining them with the remaining goodness fields.
        quality_components = summary.clone()
        if quality_components.shape[-1] >= 3:
            quality_components[..., 2] = 1.0 - quality_components[..., 2]
        if quality_components.shape[-1] >= 4:
            quality_components[..., 3] = 1.0 - quality_components[..., 3]
        return quality_components.mean(dim=-1).clamp(0.0, 1.0)

    def forward(
        self,
        z_local: Tensor,
        edge_index: Tensor | None,
        q_summary: Tensor | None = None,
        local_quality: Tensor | None = None,
        *,
        mode: GATMode | None = None,
        return_attention_weights: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor | tuple[Tensor, Tensor] | None]]:
        if z_local.ndim != 2:
            raise ValueError("z_local must have shape [N,d_model]")
        selected_mode: GATMode = mode or self.mode
        if selected_mode not in {"none", "full", "hard", "soft"}:
            raise ValueError("mode must be one of none/full/hard/soft")
        summary = self._summary(q_summary, local_quality, z_local)
        quality = self._local_quality(summary, local_quality)
        prior = (1.0 - quality).clamp(0.0, 1.0)

        if selected_mode == "none":
            # Deliberately return before touching self.gat; this is important
            # for both efficiency and a genuine No-GAT ablation.
            gate = torch.zeros_like(quality)
            return z_local, {
                "gat_gate": gate,
                "local_quality": quality,
                "gat_gate_prior": prior,
                "gat_gate_prior_loss": z_local.new_zeros(()),
                "gat_attention_weights": None,
            }

        if edge_index is None:
            edge_index = torch.empty(2, 0, dtype=torch.long, device=z_local.device)
        z_gat, attention = self.gat(
            z_local,
            edge_index,
            return_attention_weights=True,
        )
        if selected_mode == "full":
            gate = torch.ones_like(quality)
        elif selected_mode == "hard":
            gate = (quality < self.quality_threshold).to(z_local.dtype)
        else:
            bounded_prior = prior.clamp(self.epsilon, 1.0 - self.epsilon)
            prior_logit = torch.log(bounded_prior) - torch.log1p(-bounded_prior)
            correction = 0.25 * torch.tanh(
                self.gate_correction(summary).squeeze(-1)
            )
            gate = torch.sigmoid(prior_logit + correction)
        z_final = (1.0 - gate.unsqueeze(-1)) * z_local + gate.unsqueeze(-1) * z_gat
        gate_prior_loss = F.mse_loss(gate, prior)
        return z_final, {
            "gat_gate": gate,
            "local_quality": quality,
            "gat_gate_prior": prior,
            "gat_gate_prior_loss": gate_prior_loss,
            "gat_attention_weights": attention if return_attention_weights else None,
        }


QualityGatedGAT = QualityGatedSpatialGAT
SpatialGAT = QualityGatedSpatialGAT

__all__ = [
    "GATMode",
    "GATv2Layer",
    "GATv2Network",
    "QualityGatedGAT",
    "QualityGatedSpatialGAT",
    "SpatialGAT",
]
