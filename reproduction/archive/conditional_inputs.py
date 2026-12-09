"""New cold contexts use new train-only scalers/types; frozen raw pools reused."""
from pathlib import Path
from functools import lru_cache
import hashlib,importlib.util,json,sys
import numpy as np,pandas as pd,torch
BASE=Path('/dev/shm/wheat_dualenv_selection_20261109_v1');DATA=BASE/'cold_inputs';TYPE=BASE/'cold_types'
SOURCE=Path('/dev/shm/wheat_source_expansion_comparison_20261108_v1')
KEY=['county_code','yield_year'];NODE=KEY+['grid_id']
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=importlib.util.spec_from_file_location('frozen_dualenv_raw_source',SOURCE/'code/inputs.py');raw_loader=importlib.util.module_from_spec(s);sys.modules[s.name]=raw_loader;s.loader.exec_module(raw_loader)
from wheat_yield.data.preprocessing.environment_missingness import EnvironmentStatistics
from scripts.cloud.main12_tensor_pool import select_pool
from wheat_yield.data.calendar_validation_v2_context import validation_context

@lru_cache(maxsize=1)
def membership():return pd.read_parquet(DATA/'scope_membership.parquet')
@lru_cache(maxsize=128)
def type_model(task_id):
    from catboost import CatBoostClassifier
    folder=TYPE/'models'/task_id;r=read(folder/'receipt.json');plan=read(TYPE/'plan.json')
    assert r['plan_sha256']==sha(TYPE/'plan.json') and r['parameters']==plan['parameters']
    for n,h in r['files'].items():assert sha(folder/n)==h
    keys=pd.read_parquet(folder/'fit_keys.parquet');assert sorted(map(int,keys.yield_year.unique()))==r['fit_years']
    model=CatBoostClassifier();model.load_model(str(folder/'model.cbm'))
    return model,r,set(keys.county_code),set(keys.grid_id)

def attach(raw,nodes,spec,role):
    year=int(nodes.yield_year.iloc[0]);request=f'loyo_{year}' if role=='train' and f'loyo_{year}' in spec['requests'] else 'outer_train_final'
    model,r,counties,grids=type_model(spec['requests'][request])
    if role=='train':assert year not in r['fit_years']
    else:
        assert max(r['fit_years'])<year and not set(nodes.county_code)&counties and not set(nodes.grid_id)&grids
    x,_=raw_loader.features.feature_matrix(raw,nodes,context_id=spec['context'])
    q=model.predict_proba(x,thread_count=2)[:,1];safe=np.clip(q,1e-12,1-1e-12)
    confidence=1-(-safe*np.log(safe)-(1-safe)*np.log1p(-safe))/np.log(2)
    confidence[~nodes.county_code.str[:2].isin(r['fit_provinces']).to_numpy()]=0
    return dict(raw,type_fractions=np.column_stack([1-q,q,np.zeros(len(q))]).astype(np.float32),type_confidence=confidence.astype(np.float32))

def cold_context(case):
    scope=case+'_inner';m=membership();m=m[m.case.eq(case)].copy()
    basis=DATA/'scopes'/scope/'basis.json';b=read(basis);tr=m[m.role.eq('train')];va=m[m.role.eq('validation')]
    assert not set(tr.county_code)&set(va.county_code)
    assert tr.yield_year.max()<va.yield_year.min() and va.yield_year.le(2022).all()
    pd.testing.assert_frame_equal(tr[KEY].sort_values(KEY).reset_index(drop=True),pd.DataFrame(b['training_keys']),check_dtype=False)
    sf=DATA/'statistics'/scope/'statistics.json';a=read(DATA/'statistics/audit.json');r=next(r for r in a['reports'] if r['scope']==scope)
    assert sha(sf)==r['statistics_sha256'] and sha(basis)==r['basis_sha256'] and r['shared_physical_grids']==0
    stats={}
    for name,v in read(sf).items():
        for key in ['features','mean','scale','observed_count']:v[key]=tuple(v[key])
        stats[name]=EnvironmentStatistics(**v)
        assert v['fold_id']==b['context'] and v['membership_sha256']==sha(basis)
    plan=read(TYPE/'plan.json');spec=next(r for r in plan['scopes'] if r['scope']==scope)
    columns=KEY+['area_ha','yield_total_kg_ha','production_t','county_land_ha','expected_nodes'];labels=[];label_hashes={}
    old=raw_loader.PARENT/'label_admission_v1/temporal/train_validation_labels.parquet'
    for origin,path in [('original',old),('recovered_optional_v2',SOURCE/'assets/release/new_source_labels.parquet')]:
        subset=m.loc[m.input_pool.eq(origin),KEY]
        if subset.empty:continue
        if origin=='original':assert sha(path)==read(path.parent/'audit.json')['files'][path.name]
        filters=[[('yield_year','==',int(y)),('county_code','in',g.county_code.tolist())] for y,g in subset.groupby('yield_year')]
        y=subset.merge(pd.read_parquet(path,columns=columns,filters=filters),on=KEY,validate='one_to_one',how='left')
        assert y[columns].notna().all().all() and y[['area_ha','yield_total_kg_ha','production_t']].gt(0).all().all()
        labels.append(y);label_hashes[str(path)]=sha(path)
    labels=pd.concat(labels,ignore_index=True);assert len(labels)==len(m)
    blocks={'train':[],'validation':[]};metas={'train':[],'validation':[]}
    for year in sorted(map(int,m.yield_year.unique())):
        for role in blocks:
            wanted=m[m.yield_year.eq(year)&m.role.eq(role)]
            if wanted.empty:continue
            current,n,bag=select_pool(*raw_loader.raw_pool(year),wanted.assign(primary_input_eligible=True),role)
            current=attach(current,n,spec,role)
            x,_=raw_loader.optional.adapt_calendar_inputs(current,stats,expected_fold_id=b['context'],expected_membership_sha256=sha(basis),variant='typed')
            assert all(torch.isfinite(v).all() for v in x.values() if v.is_floating_point())
            targets=bag[KEY].merge(labels,on=KEY,validate='one_to_one')
            np.testing.assert_allclose(targets.county_land_ha,bag.county_land_ha,rtol=1e-8,atol=.01)
            truth={}
            if role=='train':
                for k,col in [('area_ha','area_ha'),('yield_kg_ha','yield_total_kg_ha'),('production_t','production_t')]:truth[k]=torch.tensor(targets[col].to_numpy(float),dtype=torch.float32,device='cuda')
                for k in ['area_available','yield_available','production_available']:truth[k]=torch.ones(len(targets),dtype=torch.bool,device='cuda')
            blocks[role].append(dict(inputs={k:v.cuda() for k,v in x.items()},county_index_cpu=current['county_index'],labels=truth,county_keys=list(zip(bag.county_code,map(int,bag.yield_year)))))
            metas[role].append(targets)
    cfg=read(raw_loader.PARENT/'main_cases/lead60_spatiotemporal/preparation/config.json');cfg['schema']='prescribed-calendar-validation/v2'
    cfg['data'].update(generalization_design='blocked_forward',outer_fold=int(case.split('fold')[1].split('_')[0]),outer_year=int(case[-4:]),selection_level='inner')
    meta=pd.concat(metas['train'],ignore_index=True);validation=pd.concat(metas['validation'],ignore_index=True)
    assert len(meta)==r['training_rows'] and len(validation)==r['validation_rows']
    release=dict(case=case,level='dual_environment_cold_inner',context=b['context'],membership_sha256=sha(basis),statistics_sha256=sha(sf),
        auxiliary_bundle_sha256=sha(TYPE/'plan.json'),pool_audit_sha256=sha(SOURCE/'assets/pool_metadata/audit.json'),
        label_access=dict(source_sha256=hashlib.sha256(json.dumps(label_hashes,sort_keys=True).encode()).hexdigest(),sources=label_hashes,outer_validation_targets_read=False),
        source_count=len(meta),cold_validation_count=len(validation),final2024_read=False)
    return dict(cfg=cfg,stats=stats,train=blocks['train'],validation=blocks['validation'],meta=meta,validation_labels=validation,
        release=release,history=[],history_keys=set(),history_rows=0,proofs=[],case=case)
