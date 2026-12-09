"""Construct the exact shared-query + value-bypass + conditional-head model."""
import torch
from torch import nn
from wheat_yield.models.calendar_baseline_models import CalendarBaselineAreaYieldModel
from wheat_yield.models.shared_query import MasterQueryLayer
from wheat_yield.models.conditional_head import install

def build_model(config):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model=CalendarBaselineAreaYieldModel(config,variant='typed')
        for name in ('remote_sensing_encoder','meteorology_encoder'):
            encoder=getattr(model.backbone,name)
            encoder.layers=nn.ModuleList([MasterQueryLayer(layer) for layer in encoder.layers])
            for layer in encoder.layers:
                layer.self_attention.v_projection=nn.Identity()
        install(model,'soil_head_gain')
    if sum(p.numel() for p in model.parameters())!=176731:
        raise RuntimeError('Architecture does not match the final model')
    return model
