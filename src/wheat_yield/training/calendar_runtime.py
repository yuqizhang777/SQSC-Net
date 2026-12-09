"""Calendar-only runtime; reuse checkpoint/evaluation math, not old stage gates."""

import copy
import torch

from . import joint_runtime as jr
from wheat_yield.configuration import config_hash
from wheat_yield.models.calendar_area_yield_model import CalendarAreaYieldModel, DIMS
from wheat_yield.data.calendar_context import calendar_context, DESIGNS, LEADS

MODEL_FIELDS = (*jr.MODEL_FIELDS, "calendar_features")


class CalendarBatchAdapter(jr.MappingBatchAdapter):
    def __call__(self, model, batch):
        source = batch["model_inputs"]
        if set(MODEL_FIELDS) - set(source) or source["x_rs"].shape[1:] != (2, 12, 9):
            raise ValueError("Calendar complete-bag input contract missing")
        return model({name: source[name] for name in MODEL_FIELDS})


class CalendarTrainingRuntime(jr.JointTrainingRuntime):
    def __init__(self, config, statistics, criterion, evidence, *, device="cpu"):
        self.config = copy.deepcopy(config)
        data = self.config["data"]
        legacy = (
            config.get("schema") == "prescribed-calendar-area-yield/v1"
            and data.get("forecast_stage") == "calendar_midseason"
            and data.get("generalization_design") == "buffered_spatial_fold1"
        )
        main12 = (
            config.get("schema") == "prescribed-calendar-main12/v1"
            and data.get("generalization_design") in DESIGNS
            and data.get("forecast_lead_days") in LEADS
            and data.get("forecast_stage")
            == f"calendar_lead{data.get('forecast_lead_days')}"
        )
        if (
            not (legacy or main12)
            or data.get("total_calendar_steps") != 12
            or data.get("future_slots_masked") is not True
            or data.get("phenology_confidence_used") is not False
        ):
            raise ValueError("Separate preregistered calendar contract required")
        self.fold_id = (
            "buffered_spatial_fold1/calendar_midseason"
            if legacy
            else calendar_context(
                data["generalization_design"], data["forecast_lead_days"]
            )
        )
        for k in jr.EVIDENCE_KEYS:
            h = evidence.get(k)
            if (
                not isinstance(h, str)
                or len(h) != 64
                or any(c not in "0123456789abcdef" for c in h)
            ):
                raise ValueError("Missing evidence identity: " + k)
        self.evidence = jr.canonical(evidence)
        self.statistics = jr.JointStatisticsState(
            statistics,
            fold_id=self.fold_id,
            membership_sha256=evidence["membership_sha256"],
        )
        self.criterion = copy.deepcopy(criterion).to(device)
        self.model = CalendarAreaYieldModel(config, variant=config["variant"]).to(
            device
        )
        t = config["training"]
        if t["optimizer"] != "adamw":
            raise ValueError("Unplanned optimizer")
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=t["learning_rate"],
            weight_decay=t["weight_decay"],
        )
        self.trainer = jr.Trainer(
            self.model,
            self.optimizer,
            jr.JointLossAdapter(self.criterion),
            device=device,
            amp=t.get("amp", True),
            gradient_clip_norm=t["gradient_clip_norm"],
            grad_accum_steps=t.get("grad_accum_steps", 1),
            batch_adapter=CalendarBatchAdapter(),
            config=self.config,
        )
        self.progress = dict(
            completed_epochs=0,
            best_validation_score=None,
            stale_epochs=0,
            sampler_state=None,
        )
        self.binding = self._binding()

    def _binding(self):
        loss = self.criterion
        return jr.canonical(
            dict(
                schema="calendar-training-checkpoint/v1",
                config_sha256=config_hash(self.config),
                fold_id=self.fold_id,
                evidence=self.evidence,
                statistics=self.statistics.state_dict(),
                input_dimensions=DIMS,
                time_feature_count=4,
                variant=self.config["variant"],
                loss=dict(
                    area_scale_ha=float(loss.area_scale.detach().cpu()),
                    yield_scale_kg_ha=float(loss.yield_scale.detach().cpu()),
                    lambda_area=loss.lambda_area,
                    lambda_yield=loss.lambda_yield,
                ),
            )
        )
