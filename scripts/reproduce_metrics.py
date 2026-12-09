"""Recompute the paper's main county-level results from frozen predictions."""
from pathlib import Path
import argparse,csv,json,math
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,default=ROOT/'data/county_predictions_60d.csv')
parser.add_argument('--output',type=Path,default=ROOT/'results/reproduced_metrics.csv')
args=parser.parse_args()
groups=defaultdict(list);seen=set();keys=defaultdict(set)
with args.input.open(encoding='utf-8-sig',newline='') as f:
    for r in csv.DictReader(f):
        year=int(r['yield_year']);key=(r['model'],r['county_code'],year)
        if key in seen:raise ValueError('Duplicate evaluation prediction')
        seen.add(key);keys[r['model'],year].add(r['county_code'])
        pair=float(r['yield_total_kg_ha']),float(r['pred_yield_kg_ha'])
        if not all(map(math.isfinite,pair)):raise ValueError('Nonfinite scored prediction')
        groups[r['model'],str(year)].append(pair)
        if year in [2022,2023]:groups[r['model'],'2022-2023 pooled'].append(pair)
models=sorted({x[0] for x in keys})
for year,n in [(2022,426),(2023,429),(2024,392)]:
    reference=keys[models[0],year]
    assert len(reference)==n
    assert all(keys[m,year]==reference for m in models)
rows=[]
for (model,period),pairs in sorted(groups.items()):
    y,p=zip(*pairs);mean=sum(y)/len(y);sse=sum((a-b)**2 for a,b in pairs);sst=sum((a-mean)**2 for a in y)
    rmse=math.sqrt(sse/len(y))
    rows.append(dict(model=model,period=period,n=len(y),r2=1-sse/sst,rmse_kg_ha=rmse,mae_kg_ha=sum(abs(a-b) for a,b in pairs)/len(y),bias_kg_ha=sum(b-a for a,b in pairs)/len(y),nrmse_pct=100*rmse/mean))
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
candidate=[r for r in rows if r['model']=='soil_head_gain']
expected={'2022':.6787,'2023':.7029,'2024':.7301,'2022-2023 pooled':.6903}
assert all(round(r['r2'],4)==expected[r['period']] for r in candidate)
print(json.dumps({'county_years':1247,'prediction_rows':len(seen),'metrics_rows':len(rows),'sqsc_results':candidate},indent=2))
