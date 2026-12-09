"""Identity-initialized, gain-only conditioning inside unchanged private heads.

FiLM-inspired, not an exact reproduction or novelty claim. Independent seasonal
gain generators retain seasonal hidden-feature semantics. No output is calibrated
using a county identifier, true crop density or unavailable labels.
"""
import weakref
import torch
from torch import nn

ARMS=('constant_head_gain','soil_head_gain')
PREFIX='head_conditioners.'

class Conditions(nn.Module):
    def __init__(self,arm):
        super().__init__();assert arm in ARMS;self.arm=arm
        with torch.random.fork_rng(devices=[]):
            self.layers=nn.ModuleDict({s:nn.Linear(8,64) for s in ['winter','spring']})
            for layer in self.layers.values():nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.context=None

    def bind(self,_module,args):
        assert self.context is None,'Stale head context'
        sample=args[0];static=sample['x_static'];quality=sample['q_static']
        assert static.ndim==2 and static.shape[-1]==8 and quality.shape==(len(static),1)
        assert torch.isfinite(static).all() and torch.isfinite(quality).all() and (quality>=0).all() and (quality<=1).all()
        self.context=(static,quality)

    def clear(self,_module,_args,_out):self.context=None

    def gain(self,season,activation):
        assert self.context is not None,'Use the complete model forward to bind legal local static context'
        static,quality=self.context;assert len(static)==len(activation)
        features=static if self.arm=='soil_head_gain' else torch.zeros_like(static)
        change=.25*torch.tanh(self.layers[season](features))
        # Gain bounds refer to hidden features, NOT to final yield changes.
        return (1+quality.to(change)*change).to(activation)

class GainDropout(nn.Module):
    def __init__(self,dropout,conditions,season):
        super().__init__();self.dropout=dropout
        self._conditions=weakref.ref(conditions);self.season=season
    def forward(self,x):return self.dropout(x*self._conditions().gain(self.season,x))

def install(model,arm):
    assert arm in ARMS and not hasattr(model,'head_conditioners')
    conditions=Conditions(arm).to(next(model.parameters()).device);model.head_conditioners=conditions
    for season in ['winter','spring']:
        head=getattr(model.backbone.yield_heads,season)
        assert isinstance(head.network[2],nn.Dropout)
        head.network[2]=GainDropout(head.network[2],conditions,season)
    model.backbone.register_forward_pre_hook(conditions.bind)
    model.backbone.register_forward_hook(conditions.clear,always_call=True)
    assert sum(p.numel() for p in conditions.parameters())==1152
    assert model.backbone.yield_heads.winter.network[0] is not model.backbone.yield_heads.spring.network[0]
    return model

def added(name):return name.startswith(PREFIX)

def algebra_tests(model):
    c=model.head_conditioners;device=next(c.parameters()).device
    with torch.no_grad():
        static=torch.ones(4,8,device=device);quality=torch.tensor([[0.],[.25],[.5],[1.]],device=device)
        activation=torch.ones(4,64,device=device)
        c.context=(static,quality)
        for s in ['winter','spring']:torch.testing.assert_close(c.gain(s,activation),activation,rtol=0,atol=0)
        for layer in c.layers.values():layer.weight.fill_(1);layer.bias.fill_(.2)
        positive=c.gain('winter',activation);c.context=(-static,quality);negative=c.gain('winter',activation)
        assert positive.min()>=.75 and positive.max()<=1.25 and negative.min()>=.75 and negative.max()<=1.25
        torch.testing.assert_close(positive[0],activation[0],rtol=0,atol=0)
        if c.arm=='soil_head_gain':assert not torch.equal(positive[1:],negative[1:])
        else:torch.testing.assert_close(positive,negative,rtol=0,atol=0)
        for layer in c.layers.values():layer.weight.zero_();layer.bias.zero_()
        c.context=None
    return True
