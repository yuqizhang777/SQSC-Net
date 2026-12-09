"""Prepare exactly the archived source/history/validation contexts on CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
from legacy_inputs import activate, cpu_construction, context_stream, REPO

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def prepare(asset_root, output, year, fold, stage, audit_only=False):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use an empty output directory; prior prepared inputs are immutable')
    output.mkdir(parents=True,exist_ok=True)
    # Small frozen support files are released with the code rather than
    # duplicated in the large data archive. Reject non-identical existing files.
    import shutil
    additions={
      'conditional_inputs.py':'root/wheat_conditional_head_gain_20261112_v1/code/inputs.py',
      'final2024_freeze.json':'root/autodl-tmp/wheat_calendar_main12_20261023_v1/final_evaluation_v1/freeze.json'}
    for name,relative in additions.items():
        extra=REPO/'reproduction/archive'/name;target=Path(asset_root)/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha(target)!=sha(extra):raise ValueError('Archived support file differs: '+name)
        if not target.exists():shutil.copy2(extra,target)
    activate(asset_root)
    import torch
    torch.set_num_threads(2)
    start=time.monotonic()
    index={'year':year,'fold':fold,'stage':stage,'lead_days':60,'contexts':{},'files':{}}
    with cpu_construction():
      for name,c in context_stream(year,fold,stage,device='cpu'):
          folder=output/name;folder.mkdir()
          record={'config':c['cfg'],'source_rows':len(c['meta']),
                  'history_rows':c['history_rows'],
                  'area_scale':float(c['meta'].area_ha.mean()),
                  'yield_scale':float(c['meta'].yield_total_kg_ha.mean()),
                  'roles':{},'history_keys':[[str(a),int(b)] for a,b in sorted(c['history_keys'])]}
          assert int(c['meta'].yield_year.max())<year
          for role in ['train','history','validation']:
              record['roles'][role]=[]
              for i,b in enumerate(c[role]):
                  result={'inputs':{k:v.detach().cpu().contiguous() for k,v in b['inputs'].items()},
                          'county_index_cpu':torch.as_tensor(b['county_index_cpu']).clone(),
                          'labels':{k:v.detach().cpu().contiguous() for k,v in b['labels'].items()},
                          'county_keys':[[str(a),int(y)] for a,y in b['county_keys']]}
                  if role=='validation' and stage=='outer' and result['labels']:
                      raise ValueError('Outer forecast inputs must not contain target labels')
                  if audit_only:
                      record['roles'][role].append({'county_count':len(result['county_keys']),'nodes':len(result['inputs']['x_rs'])})
                      continue
                  p=folder/f'{role}_{i:02}.pt';torch.save(result,p)
                  rel=p.relative_to(output).as_posix();index['files'][rel]=sha(p)
                  record['roles'][role].append(rel)
          if stage=='inner':
              p=folder/'validation_labels.csv';c['validation_labels'].to_csv(p,index=False)
              rel=p.relative_to(output).as_posix();index['files'][rel]=sha(p);record['validation_labels']=rel
          index['contexts'][name]=record
          del c
    index['preparation_seconds']=time.monotonic()-start
    index['audit_only']=audit_only
    (output/'prepared.json').write_text(json.dumps(index,indent=2),encoding='utf-8')
    print(json.dumps({'contexts':len(index['contexts']),'files':len(index['files']),'seconds':index['preparation_seconds'],
                      'training_started':False,'output':str(output)}),flush=True)
    return index

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--year',type=int,choices=[2022,2023,2024],required=True)
    p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--stage',choices=['inner','outer'],required=True)
    p.add_argument('--audit-only',action='store_true',help='Check input guards and counts without saving full tensors')
    a=p.parse_args();prepare(a.assets,a.output,a.year,a.fold,a.stage,a.audit_only)
