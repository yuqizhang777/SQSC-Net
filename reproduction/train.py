"""Train SQSC-Net using the frozen county batches and historical-only selection.

The default refit length is read from the released year/fold configuration.
No evaluation target table is opened by this program.
"""
from pathlib import Path
import argparse,contextlib,hashlib,json,math,os,random,sys,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from legacy_inputs import REPO, extract_functions
sys.path.insert(0,str(REPO/'src'))
from wheat_yield.models.calendar_baseline_models import CalendarBaselineAreaYieldModel
from wheat_yield.models.shared_query import MasterQueryLayer
from wheat_yield.models.conditional_head import install
from wheat_yield.losses.joint_area_yield import JointAreaYieldLoss,aggregate_joint_predictions

INITIAL='e900be12f592fae0fccbd1bac646bd88c4fb445f64bcaee745c7ba69dfa3212c'
def capture():
    return random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []

def restore(state):
    random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
    if state[3] and torch.cuda.is_available():torch.cuda.set_rng_state_all(state[3])
def digest(model):
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):
        h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def initial_model(config,assets,device):
    path=assets/'root/wheat_recovery_20261110_v1/cold_states/transformer_full_seed42.pt'
    entries=json.loads((assets/'ASSET_MANIFEST.json').read_text())['files']
    expected=next(x['sha256']for x in entries if x['path']==path.relative_to(assets).as_posix())
    if sha(path)!=expected:raise ValueError('The archived initialization was modified')
    # This pickle is accepted only after the published archive hash and the
    # per-file hash have been verified; never use an untrusted checkpoint here.
    cold=torch.load(path,map_location='cpu',weights_only=False)
    assert cold['optimizer_steps']==0 and cold['seed']==42
    model=CalendarBaselineAreaYieldModel(config,variant='typed')
    model.load_state_dict(cold['model'],strict=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        for name in ['remote_sensing_encoder','meteorology_encoder']:
            encoder=getattr(model.backbone,name)
            encoder.layers=nn.ModuleList([MasterQueryLayer(x)for x in encoder.layers])
            for layer in encoder.layers:layer.self_attention.v_projection=nn.Identity()
    install(model,'soil_head_gain')
    if digest(model)!=INITIAL:raise ValueError('Cold SQSC-Net tensors differ from the accepted experiment')
    state=cold['rng'];random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
    if device.type=='cuda':torch.cuda.set_rng_state_all(state[3])
    return model.to(device)

def sampler_modules(assets):
    root=assets/'root/wheat_validation_redesign_20261025_v2/runtime'
    native=extract_functions('public_native_batches',root/'scripts/cloud/train_calendar_typed.py',
                             ['batches'],{'np':np,'torch':torch})
    p=assets/'root/wheat_expanded_B_status_repair_fit_20261101_v1/attempt1/expanded_history_training_core.py'
    paired=extract_functions('public_paired_batches',p,['append_bags','paired_batches'],{'np':np,'torch':torch})
    p=assets/'root/wheat_B_baseline_weight_control_20261103_v1/history_area_balance_core.py'
    balance=extract_functions('public_balanced_loss',p,['HistoricalAreaBalanceLoss','with_history_weights'],
                             {'torch':torch,'JointAreaYieldLoss':JointAreaYieldLoss})
    return native,paired,balance

def load_blocks(directory,index,record,device):
    result={}
    for role,paths in record['roles'].items():
        result[role]=[]
        for name in paths:
            p=directory/name
            if sha(p)!=index['files'][name]:raise ValueError('Prepared data changed: '+name)
            b=torch.load(p,map_location='cpu',weights_only=True)
            b['inputs']={k:v.to(device)for k,v in b['inputs'].items()}
            b['labels']={k:v.to(device)for k,v in b['labels'].items()}
            b['county_index_cpu']=b['county_index_cpu'].numpy()
            b['county_keys']=[(str(c),int(y))for c,y in b['county_keys']]
            result[role].append(b)
    return result

def stream(blocks,record,native,paired,balance,epoch):
    for b in paired.paired_batches(blocks['train'],blocks['history'],native.batches,seed=42+epoch,arm='B3'):
        if record['history_rows']:
            yield balance.with_history_weights(b,{tuple(k)for k in record['history_keys']},
                                               record['source_rows'],record['history_rows'],'uniform_more20')
        else:
            yield {**b,'labels':{**b['labels'],'area_supervision_weight':torch.ones_like(b['labels']['area_ha'])}}

def epoch(model,optimizer,scaler,loss_fn,batches,device,amp):
    model.train();values=[];updates=0
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        context=torch.autocast(device_type='cuda',dtype=torch.float16) if amp else contextlib.nullcontext()
        with context:
            x=batch['model_inputs'];outputs=model(x)
            loss=loss_fn(outputs,county_index=x['county_index'],labels=batch['labels'])['loss']
        if not torch.isfinite(loss):raise ValueError('Non-finite training loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        before=scaler.get_scale();scaler.step(optimizer);scaler.update()
        updates+=int(scaler.get_scale()>=before);values.append(float(loss.detach()))
    return {'loss':float(np.mean(values)),'updates':updates}

def predict(model,blocks,native):
    rows=[];model.eval()
    with torch.no_grad():
        for b in native.batches(blocks,seed=42,shuffle=False,counties_per_batch=32):
            x=b['model_inputs'];q=aggregate_joint_predictions(model(x),x['county_index'],counties=len(b['county_keys']))
            arrays={k:q[k].cpu().double().numpy()for k in ['area_ha','yield_kg_ha','production_t']}
            for i,(c,y)in enumerate(b['county_keys']):
                rows.append({'county_code':c,'yield_year':y,**{'pred_'+k:float(v[i])for k,v in arrays.items()}})
    return pd.DataFrame(rows).sort_values(['county_code','yield_year']).reset_index(drop=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--selection',type=Path,help='Selection JSON generated by an internal-validation run')
    p.add_argument('--resume',action='store_true',help='Resume the last complete epoch after validating the input identity')
    p.add_argument('--check-only',action='store_true',help='Verify cold tensors, one complete batch and frozen-weight prediction; no updates')
    a=p.parse_args();device=torch.device(a.device);torch.set_num_threads(2)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but not available; --device cpu is supported for checks')
    if a.output.exists()and any(a.output.iterdir())and not a.resume:raise FileExistsError('Use a new output directory or --resume')
    a.output.mkdir(parents=True,exist_ok=True)
    index=json.loads((a.prepared/'prepared.json').read_text());year,fold=index['year'],index['fold']
    if index.get('audit_only'):raise ValueError('Audit-only input records cannot be used for training')
    config_file=REPO/f'configs/sqsc_{year}_fold{fold}.json'
    file_manifest=json.loads((REPO/'manifest.json').read_text())
    expected=next(x['sha256']for x in file_manifest if x['file']==config_file.relative_to(REPO).as_posix())
    if sha(config_file)!=expected:raise ValueError('Released model configuration changed')
    cfg=json.loads(config_file.read_text())
    native,paired,balance=sampler_modules(a.assets)
    states={}
    for name,record in index['contexts'].items():
        model=initial_model(cfg,a.assets,device)
        blocks=load_blocks(a.prepared,index,record,device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
        amp=device.type=='cuda' and bool(cfg['training']['amp'])
        scaler=torch.amp.GradScaler('cuda',enabled=amp)
        loss_fn=balance.HistoricalAreaBalanceLoss(training_area_scale_ha=record['area_scale'],training_yield_scale_kg_ha=record['yield_scale'],lambda_area=.5,lambda_yield=.5).to(device)
        states[name]={'model':model,'blocks':blocks,'optimizer':optimizer,'scaler':scaler,'loss':loss_fn,'record':record,'amp':amp,'rng':capture()}
    if a.check_only:
        result={'initial_model_sha256':INITIAL,'contexts':{},'optimizer_updates':0}
        for name,s in states.items():
            b=next(stream(s['blocks'],s['record'],native,paired,balance,0));s['model'].eval()
            with torch.no_grad():v=s['loss'](s['model'](b['model_inputs']),county_index=b['model_inputs']['county_index'],labels=b['labels'])
            assert torch.isfinite(v['loss'])
            result['contexts'][name]={'first_batch_counties':len(b['county_keys']),'loss':float(v['loss'])}
        (a.output/'check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return
    outer=index['stage']=='outer'
    epochs=int(cfg['training']['max_epochs']) if outer else 200
    if a.selection:
        choice=json.loads(a.selection.read_text())
        if (choice['year'],choice['fold'])!=(year,fold):raise ValueError('Selection case differs')
        if not outer:raise ValueError('Selection input is only for outer refit')
        epochs=int(choice['selected_epoch'])
    if not 1<=epochs<=200:raise ValueError('Selected refit length is outside the declared budget')
    identity={'prepared_sha256':sha(a.prepared/'prepared.json'),'code_sha256':sha(Path(__file__)),
              'year':year,'fold':fold,'stage':index['stage'],'epoch_budget':epochs,'device_type':device.type}
    history=[];best=float('inf');best_epoch=0
    if a.resume:
        state=torch.load(a.output/'last.pt',map_location=device,weights_only=False)
        if state['identity']!=identity:raise ValueError('Resume configuration or prepared inputs changed')
        history=state['history'];best=state['best'];best_epoch=state['best_epoch']
        for name,s in states.items():
            saved=state['states'][name];s['model'].load_state_dict(saved['model'],strict=True)
            s['optimizer'].load_state_dict(saved['optimizer']);s['scaler'].load_state_dict(saved['scaler'])
            rng=saved['rng'];s['rng']=(rng[0],rng[1],rng[2].cpu(),[x.cpu()for x in rng[3]])
    for e in range(len(history),epochs):
        if not outer and e>=100 and e-best_epoch>=15:break
        item={'epoch':e+1,'contexts':{}};cold=[];historical=[]
        for name,s in states.items():
            restore(s['rng'])
            item['contexts'][name]=epoch(s['model'],s['optimizer'],s['scaler'],s['loss'],stream(s['blocks'],s['record'],native,paired,balance,e),device,s['amp'])
            if not outer:
                pred=predict(s['model'],s['blocks']['validation'],native)
                truth_file=s['record']['validation_labels']
                if sha(a.prepared/truth_file)!=index['files'][truth_file]:raise ValueError('Internal validation labels changed')
                truth=pd.read_csv(a.prepared/truth_file,dtype={'county_code':str})
                if 'yield_total_kg_ha'not in truth:truth['yield_total_kg_ha']=truth['yield_kg_ha']
                q=pred.merge(truth,on=['county_code','yield_year'],validate='one_to_one')
                if len(q)!=len(pred):raise ValueError('Internal validation key mismatch')
                errors=(q.pred_yield_kg_ha-q.yield_total_kg_ha).to_numpy(float)
                (cold if name=='cold'else historical).extend(errors.tolist())
            s['rng']=capture()
        if not outer:
            cr=math.sqrt(math.fsum(float(x)**2 for x in cold)/len(cold))
            hr=math.sqrt(math.fsum(float(x)**2 for x in historical)/len(historical))
            score=math.hypot(cr,hr)/math.sqrt(2)
            if not np.isfinite(score):raise ValueError('Invalid selection score')
            item['selection_rmse']=score
            if score<best:best,best_epoch=score,e+1
        history.append(item);(a.output/'history.json').write_text(json.dumps(history,indent=2))
        checkpoint={'identity':identity,'history':history,'best':best,'best_epoch':best_epoch,
                    'states':{name:{'model':s['model'].state_dict(),'optimizer':s['optimizer'].state_dict(),
                                    'scaler':s['scaler'].state_dict(),'rng':s['rng']}for name,s in states.items()}}
        tmp=a.output/'last.pending.pt';torch.save(checkpoint,tmp);os.replace(tmp,a.output/'last.pt')
        print(json.dumps(item),flush=True)
        if not outer and e+1>=100 and e+1-best_epoch>=15:break
    if not outer:
        (a.output/'selection.json').write_text(json.dumps({'year':year,'fold':fold,'selected_epoch':best_epoch,'selection_rmse':best,'evaluated_epochs':len(history),'outer_targets_read':False},indent=2))
    else:
        if len(states)!=1:raise ValueError('Exactly one outer fit expected')
        s=next(iter(states.values()));pred=predict(s['model'],s['blocks']['validation'],native)
        pred.to_csv(a.output/'forecasts.csv',index=False)
        torch.save(s['model'].state_dict(),a.output/'model_state.pt')
        (a.output/'forecast_freeze.json').write_text(json.dumps({'year':year,'fold':fold,'epochs':epochs,'forecasts_sha256':sha(a.output/'forecasts.csv'),'outer_targets_read':False},indent=2))

if __name__=='__main__':main()
