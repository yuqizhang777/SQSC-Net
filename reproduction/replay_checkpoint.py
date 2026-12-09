"""Check supplied inputs and pretrained weights against the frozen forecasts."""
from pathlib import Path
import argparse,json
import pandas as pd
import torch
from train import REPO,sha,initial_model,sampler_modules,load_blocks,predict

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);device=torch.device('cpu')
    index=json.loads((a.prepared/'prepared.json').read_text())
    if index['stage']!='outer' or index.get('audit_only'):raise ValueError('Full outer inputs required')
    year,fold=index['year'],index['fold'];name=f'sqsc_{year}_fold{fold}'
    cfg=json.loads((REPO/'configs'/f'{name}.json').read_text())
    manifest=json.loads((REPO/'checkpoints/manifest.json').read_text())
    row=next(x for x in manifest if x['year']==year and x['fold']==fold)
    checkpoint=REPO/row['checkpoint']
    if sha(checkpoint)!=row['export_sha256']:raise ValueError('Released checkpoint hash differs')
    model=initial_model(cfg,a.assets,device);model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    native,_,_=sampler_modules(a.assets)
    record=next(iter(index['contexts'].values()));blocks=load_blocks(a.prepared,index,record,device)
    generated=predict(model,blocks['validation'],native)
    original=pd.read_csv(REPO/'data/county_predictions_60d.csv',dtype={'county_code':str})
    original=original[original.model.eq('soil_head_gain')&original.case.eq(f'blocked_forward_fold{fold}_year{year}')]
    merged=original.merge(generated,on=['county_code','yield_year'],suffixes=('_frozen','_replayed'),validate='one_to_one')
    if len(merged)!=len(original):raise ValueError('Missing expected evaluation counties')
    import numpy as np
    np.testing.assert_allclose(merged.pred_yield_kg_ha_replayed,merged.pred_yield_kg_ha_frozen,rtol=2e-6,atol=.03)
    result={'year':year,'fold':fold,'forecast_counties':len(generated),'matched_evaluation_counties':len(merged),
            'max_abs_yield_difference':float((merged.pred_yield_kg_ha_replayed-merged.pred_yield_kg_ha_frozen).abs().max()),
            'rtol':2e-6,'atol_kg_ha':.03,'optimizer_updates':0,'passed':True}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()
