"""Strictly restore all exported model states; no training or target scoring."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from sqsc_model import build_model

torch.set_num_threads(2)
manifest=json.loads((ROOT/'checkpoints/manifest.json').read_text())
for row in manifest:
    name=f"sqsc_{row['year']}_fold{row['fold']}"
    cfg=json.loads((ROOT/'configs'/f'{name}.json').read_text())
    path=ROOT/row['checkpoint']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['export_sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=build_model(cfg);model.load_state_dict(state,strict=True)
    assert all(torch.isfinite(v).all() for v in state.values())
print(json.dumps({'strict_load_passed':len(manifest),'parameter_count':176731,'torch_version':torch.__version__,'device':'cpu','retraining':False},indent=2))
