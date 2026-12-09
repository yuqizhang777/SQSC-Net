"""Isolated query-as-parameter adaptation,NOT an exact L-TAE reproduction.

Reference: Sainte Fare Garnot and Landrieu,arXiv:2007.00586.
We retain projected values,residual T-by64 sequence,and downstream fusion.
Independent project implementation; no author repository code/weights vendored.
"""
from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F
from wheat_yield.models.calendar_area_yield_model import CalendarAreaYieldModel
from wheat_yield.models.informer import _masked_softmax


class MasterQueryAttention(nn.Module):
    def __init__(self,reference):
        super().__init__()
        self.n_heads=reference.n_heads;self.head_dim=reference.head_dim
        self.scale=self.head_dim**-.5
        for name in ['k_projection','v_projection','out_projection','attention_dropout']:
            setattr(self,name,getattr(reference,name))
        self.master_query=nn.Parameter(torch.empty(self.n_heads,self.head_dim))
        nn.init.normal_(self.master_query,mean=0.,std=math.sqrt(2./self.head_dim))

    def forward(self,x,time_mask):
        valid=time_mask.to(dtype=torch.bool,device=x.device)
        if x.ndim!=3 or valid.shape!=x.shape[:2]:raise ValueError('Explicit temporal mask required')
        x=x.masked_fill(~valid[...,None],0);batch,length,width=x.shape
        def project(layer):return layer(x).view(batch,length,self.n_heads,self.head_dim).transpose(1,2)
        keys=project(self.k_projection);values=project(self.v_projection)
        queries=self.master_query[None,:,None,:].expand(batch,-1,length,-1)
        scores=torch.matmul(queries,keys.transpose(-2,-1))*self.scale
        attention=_masked_softmax(scores,valid)*valid[:,None,:,None].to(scores.dtype)
        context=torch.matmul(self.attention_dropout(attention),values)
        context=context.transpose(1,2).contiguous().view(batch,length,width)
        output=self.out_projection(context).masked_fill(~valid[...,None],0)
        return output,attention


class MasterQueryLayer(nn.Module):
    def __init__(self,reference):
        super().__init__()
        self.self_attention=MasterQueryAttention(reference.self_attention)
        for name in ['norm_attention','norm_ff','ff_in','ff_out','dropout']:
            setattr(self,name,getattr(reference,name))

    def forward(self,x,time_mask):
        valid=time_mask.to(dtype=torch.bool,device=x.device)
        x=x.masked_fill(~valid[...,None],0);availability=valid[...,None].to(x.dtype)
        out,attention=self.self_attention(self.norm_attention(x),time_mask=valid)
        x=(x+self.dropout(out))*availability
        ff=self.ff_out(self.dropout(F.gelu(self.ff_in(self.norm_ff(x)))))
        return (x+self.dropout(ff))*availability,attention


class CalendarMQEModel(CalendarAreaYieldModel):
    def __init__(self,config,variant='typed'):
        if config.get('comparison',{}).get('name')!='master_query' or variant!='typed':
            raise ValueError('Explicit query-as-parameter contract required')
        assert config['model']['attention_type']=='full'
        super().__init__(config,variant=variant)
        with torch.random.fork_rng(devices=[]):
            for encoder in [self.backbone.remote_sensing_encoder,self.backbone.meteorology_encoder]:
                encoder.layers=nn.ModuleList([MasterQueryLayer(layer) for layer in encoder.layers])


def configuration(base,epochs):
    cfg=deepcopy(base)
    assert cfg['model']['gat_mode']=='none' and cfg['model']['use_reliability_gate'] is False
    assert cfg['data']['total_calendar_steps']==12 and cfg['model']['d_model']==64
    cfg['model']['attention_type']='full'
    cfg['comparison']=dict(name='master_query',kind='query_as_parameter_attention_adapter',
        paper_architecture_exact_replication=False,forecast_inputs_and_labels_unchanged=True,
        model_capacity_exactly_matched=False,actual_temporal_operator='Learned head query with preserved residual sequence')
    cfg['training']['max_epochs']=int(epochs)
    return cfg


def temporal_parameter(name):
    return name.startswith(('backbone.remote_sensing_encoder.layers.','backbone.meteorology_encoder.layers.'))

def query_parameter(name):return name.endswith('.self_attention.master_query')
