"""Matched calendar encoders, not reproductions of a paper's full architecture."""

from copy import deepcopy

from .calendar_area_yield_model import CalendarAreaYieldModel, CalendarBackbone
from .informer import LSTMEncoder

NEURAL_BASELINES = ("lstm_attention", "transformer_full")


def baseline_config(primary, name):
    if name not in NEURAL_BASELINES:
        raise ValueError("Unknown frozen baseline")
    result = deepcopy(primary)
    if (
        result.get("schema") != "prescribed-calendar-main12/v1"
        or result["model"]["sequence_backbone"] != "informer"
        or result["model"]["gat_mode"] != "none"
        or result["model"]["use_reliability_gate"] is not False
    ):
        raise ValueError("Approved main12 parent required")
    result["comparison"] = dict(
        name=name,
        kind="matched_encoder_with_same_weak_supervision_and_heads",
        paper_architecture_exact_replication=False,
        forecast_inputs_and_labels_unchanged=True,
        model_capacity_exactly_matched=False,
    )
    if name == "transformer_full":
        result["model"]["attention_type"] = "full"
    return result


class CalendarLSTMBackbone(CalendarBackbone):
    """Two standard LSTM encoders; same calendar embeddings/fusion/attention pool."""

    def __init__(self, config):
        super().__init__(config)
        args = dict(
            d_model=int(config.get("d_model", 64)),
            e_layers=int(config.get("e_layers", 2)),
            dropout=float(config.get("dropout", 0.1)),
            max_steps=12,
        )
        self.remote_sensing_encoder = LSTMEncoder(9, **args)
        self.meteorology_encoder = LSTMEncoder(7, **args)

    def _encode(self, encoder, x, mask, typ, step, calendar):
        # Calendar visibility is a prefix, not a data-quality mask. A single
        # cuDNN sequence call is valid and avoids12 Python recurrent dispatches.
        if ((~mask[:, :-1]) & mask[:, 1:]).any():
            raise ValueError("Calendar LSTM requires an observed-time prefix")
        hidden = encoder.embedding(x, stage_id=step, type_id=typ)
        hidden = hidden + self.calendar_projection(calendar)
        hidden = hidden.masked_fill(~mask[..., None], 0)
        output, _ = encoder.lstm(hidden)
        output = encoder.final_norm(encoder.output_dropout(output))
        return output.masked_fill(~mask[..., None], 0)


class CalendarBaselineAreaYieldModel(CalendarAreaYieldModel):
    def __init__(self, config, variant="typed"):
        name = config.get("comparison", {}).get("name")
        if name not in NEURAL_BASELINES:
            raise ValueError("Explicit baseline identity required")
        if variant != "typed":
            raise ValueError("Same typed joint heads required for matched baselines")
        super().__init__(config, variant=variant)
        if name == "lstm_attention":
            self.backbone = CalendarLSTMBackbone(dict(config["model"]))
        elif config["model"]["attention_type"] != "full":
            raise ValueError("Transformer baseline must use full self-attention")
        self.baseline_name = name


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
