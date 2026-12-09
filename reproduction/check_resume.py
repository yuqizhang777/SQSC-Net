"""A discarded CPU software check: one update, then exact resume/replay."""
from pathlib import Path
import argparse,copy,json
import torch
from train import REPO,initial_model,sampler_modules,load_blocks,stream,epoch,capture,restore,digest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);device=torch.device('cpu')
    index=json.loads((a.prepared/'prepared.json').read_text());record=next(iter(index['contexts'].values()))
    cfg=json.loads((REPO/f"configs/sqsc_{index['year']}_fold{index['fold']}.json").read_text())
    model=initial_model(cfg,a.assets,device);native,paired,balance=sampler_modules(a.assets)
    small=copy.deepcopy(record)
    small['roles']={'train':record['roles']['train'][:1],'history':[],'validation':[]}
    blocks=load_blocks(a.prepared,index,small,device)
    # A software check uses one complete source county, not a truncated grid
    # fragment batch. This does not change the full-training sampler.
    batch=next(native.batches(blocks['train'],seed=42,shuffle=False,counties_per_batch=1))
    batch['labels']['area_supervision_weight']=torch.ones_like(batch['labels']['area_ha'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    loss=balance.HistoricalAreaBalanceLoss(training_area_scale_ha=record['area_scale'],training_yield_scale_kg_ha=record['yield_scale'],lambda_area=.5,lambda_yield=.5)
    initial=digest(model);first=epoch(model,opt,scaler,loss,[batch],device,False)
    assert digest(model)!=initial
    saved=copy.deepcopy({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'rng':capture()})
    uninterrupted=epoch(model,opt,scaler,loss,[batch],device,False);expected=digest(model)
    model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler']);restore(saved['rng'])
    resumed=epoch(model,opt,scaler,loss,[batch],device,False)
    assert resumed==uninterrupted and digest(model)==expected
    report={'passed':True,'device':'cpu','optimizer_updates_executed':3,'reported_model_weights_modified':False,
            'discarded_software_check':True,'resume_loss_exact':True,'resume_parameters_exact':True,
            'first_batch_counties':len(batch['county_keys']),'first_update_loss':first['loss']}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
