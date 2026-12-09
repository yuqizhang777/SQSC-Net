"""Load the frozen 60-day input pipeline without changing its science code.

Run in a dedicated Python process: the path bridge maps historical absolute
paths to a user-selected asset directory. Numerical guards remain enabled.
"""
from pathlib import Path
import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import types

REPO = Path(__file__).resolve().parents[1]
_ROOT = None
_ORIGINAL_LOADS = json.loads
_ALIASES = {
    '/dev/shm/wheat_source_expansion_comparison_20261108_v1': '/root/wheat_recovery_20261110_v1/source',
    '/dev/shm/wheat_dualenv_selection_20261109_v1': '/root/wheat_recovery_20261110_v1/dualenv',
    '/dev/shm/wheat_data_recovery_type_refit_20261108_v2': '/root/wheat_recovery_20261110_v1/types',
}

def canonical(value):
    value = str(value).replace('\\', '/')
    if _ROOT and value.startswith(str(_ROOT).replace('\\', '/') + '/'):
        return '/' + value[len(str(_ROOT).replace('\\', '/')) + 1:]
    return value

class BoundDictionary(dict):
    def __missing__(self, key):
        old = canonical(key)
        if old != key and old in self:
            return self[old]
        for alias, original in _ALIASES.items():
            if old.startswith(original + '/'):
                original_key = alias + old[len(original):]
                if original_key in self:
                    return self[original_key]
        raise KeyError(key)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def extract_functions(name, path, names, namespace):
    """Reuse literal archived functions, excluding cloud orchestration imports."""
    source = Path(path).read_text(encoding='utf-8')
    tree = ast.parse(source)
    nodes = [x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names]
    if {x.name for x in nodes} != set(names):
        raise ValueError('Missing scientific functions: ' + str(path))
    module = types.ModuleType(name)
    module.__dict__.update(namespace)
    module.__file__ = str(path)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), module.__dict__)
    sys.modules[name] = module
    return module

def activate(asset_root):
    global _ROOT
    if _ROOT is not None:
        raise RuntimeError('Activate the path bridge only once per process')
    _ROOT = Path(asset_root).resolve()
    if not (_ROOT / 'ASSET_MANIFEST.json').is_file():
        raise FileNotFoundError('Extract training_assets_60d.tar.gz first')
    init = Path.__init__
    def mapped(self, *args):
        if args and isinstance(args[0], (str, os.PathLike)):
            p = str(args[0]).replace('\\', '/')
            if p.startswith(str(_ROOT).replace('\\', '/') + '/'):
                init(self, *args)
                return
            for alias, replacement in _ALIASES.items():
                if p == alias or p.startswith(alias + '/'):
                    p = replacement + p[len(alias):]
                    break
            if p.startswith('/root/wheat_') or p.startswith('/root/autodl-tmp/wheat_'):
                args = (str(_ROOT) + p, *args[1:])
        init(self, *args)
    Path.__init__ = mapped
    original_spec=importlib.util.spec_from_file_location
    def mapped_spec(name, location=None, *args, **kwargs):
        if isinstance(location,(str,os.PathLike)):
            value=str(location).replace('\\','/')
            if value.startswith('/root/wheat_') or value.startswith('/root/autodl-tmp/wheat_calendar_main12_') or any(value.startswith(a+'/') for a in _ALIASES):
                location=str(Path(value))
        return original_spec(name,location,*args,**kwargs)
    importlib.util.spec_from_file_location=mapped_spec
    def bound_loads(*args, **kwargs):
        if 'object_hook' not in kwargs and 'object_pairs_hook' not in kwargs:
            kwargs['object_hook'] = BoundDictionary
        return _ORIGINAL_LOADS(*args, **kwargs)
    json.loads = bound_loads
    runtime = Path('/root/wheat_validation_redesign_20261025_v2/runtime')
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(REPO / 'src'))
    for name in ['wheat_yield', 'wheat_yield.data', 'wheat_yield.models', 'wheat_yield.training', 'wheat_yield.losses']:
        package = importlib.import_module(name)
        extra = str(runtime.joinpath(*name.split('.')))
        if extra not in package.__path__:
            package.__path__.append(extra)
    import numpy as np
    import pandas as pd
    import torch
    # The original selection helper has no dependency on the raw GEE exporter.
    extract_functions('scripts.cloud.main12_tensor_pool', runtime / 'scripts/cloud/main12_tensor_pool.py',
                      ['select_pool'], {'np': np, 'pd': pd, 'KEY': ['county_code', 'yield_year'],
                                        'NODE': ['county_code', 'yield_year', 'grid_id']})
    return runtime

@contextlib.contextmanager
def cpu_construction():
    """Only relocate tensor creation; retain dtype, masks and every assertion."""
    import torch
    previous = {}
    for name in ['tensor', 'as_tensor', 'ones', 'zeros', 'full', 'empty', 'arange']:
        original = getattr(torch, name)
        previous[name] = original
        def factory(*args, _original=original, **kwargs):
            if str(kwargs.get('device', '')).startswith('cuda'):
                kwargs['device'] = 'cpu'
            return _original(*args, **kwargs)
        setattr(torch, name, factory)
    cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *args, **kwargs: self.to('cpu')
    try:
        yield
    finally:
        torch.Tensor.cuda = cuda
        for name, original in previous.items():
            setattr(torch, name, original)

def contexts(year, fold, stage, device='cpu'):
    case = f'blocked_forward_fold{fold}_year{year}'
    if year not in [2022, 2023, 2024] or fold not in range(5) or stage not in ['inner', 'outer']:
        raise ValueError('Only the published 60-day years, five folds and declared stages are supported')
    if year == 2024:
        path = Path('/root/wheat_B2024_neural_20261112_v4')
        loader = load_module('public_b2024_loader', path / 'B2024_inputs_20261112.py')
        obj = loader.B2024Inputs(path, device=device)
        if stage == 'outer':
            return obj.contexts('outer', case)
        return {'cold': obj.cold_inner_context(case), **obj.contexts('inner', case)}
    loader = load_module('public_dual_contexts', Path('/root/wheat_conditional_head_gain_20261112_v1/code/inputs.py'))
    if stage == 'outer':
        return loader.raw_loader.contexts('outer', case)
    return {'cold': loader.cold_context(case), **loader.raw_loader.contexts('inner', case)}

def context_stream(year, fold, stage, device='cpu'):
    """Prepare one validation context at a time to bound host RAM use."""
    import gc
    from functools import lru_cache
    import pandas as pd
    case=f'blocked_forward_fold{fold}_year{year}'
    if year not in [2022,2023,2024] or fold not in range(5) or stage not in ['inner','outer']:
        raise ValueError('Unsupported published case')
    def clear(raw):
        for name in ['raw_pool','type_model']:
            function=getattr(raw,name,None)
            if hasattr(function,'cache_clear'):function.cache_clear()
        gc.collect()
    def bound_cache(raw):
        # The archive memoized up to 21 full years. Retaining only the current
        # year changes storage use, not arrays or the guarded transformations.
        previous=raw.raw_pool
        if hasattr(previous,'cache_clear'):previous.cache_clear()
        raw.raw_pool=lru_cache(maxsize=1)(getattr(previous,'__wrapped__',previous))
    if year==2024:
        base=Path('/root/wheat_B2024_neural_20261112_v4')
        module=load_module('public_b2024_stream',base/'B2024_inputs_20261112.py')
        loader=module.B2024Inputs(base,device=device)
        bound_cache(loader.raw_loader)
        if stage=='outer':
            c=loader.outer_context(case);yield case,c;del c;clear(loader.raw_loader);return
        c=loader.cold_inner_context(case);yield 'cold',c;del c;clear(loader.raw_loader)
        for source_year in [2020,2021]:
            source=f'blocked_forward_fold{fold}_year{source_year}';binding=loader.old_bindings[source]
            c=loader.raw_loader.source_context(source,False)
            h=loader.inner[loader.inner.outer_case.eq(case)&loader.inner.source_case.eq(source)]
            receipt=loader.verify_history_cloud_binding(case,c,binding,loader.inner_path)
            loader.hist.check_live_receipt(receipt,h,binding,loader.inner_path)
            c=loader.hist._blocks(c,h,outer_case=case,source_case=source,stage='inner',pools=loader.pools,
                admissions_root=loader.registry['legacy_history_root'],attach_typed=loader.raw_loader.attach,
                adapt_calendar_inputs=loader.raw_loader.optional.adapt_calendar_inputs,device=device)
            c['validation_labels']=module.canonical_history_validation(c['validation_labels'])
            yield source,c;del c;clear(loader.raw_loader)
        return
    loader=load_module('public_dual_stream',Path('/root/wheat_conditional_head_gain_20261112_v1/code/inputs.py'))
    raw=loader.raw_loader
    bound_cache(raw)
    if stage=='outer':
        c=raw.contexts('outer',case)[case];yield case,c;del c;clear(raw);return
    c=loader.cold_context(case);yield 'cold',c;del c;clear(raw)
    rows=pd.read_parquet(raw.INNER/'inner_label_release.parquet',filters=[('outer_case','==',case)])
    assert rows.history_year.max()<=2021
    for source,g in rows.groupby('source_case'):
        c=raw.source_context(source,False)
        c=raw.historical_inputs(c,case,source,g,'inner')
        yield source,c;del c;clear(raw)
