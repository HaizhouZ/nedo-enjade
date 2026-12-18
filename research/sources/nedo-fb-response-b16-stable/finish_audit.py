"""Verify completion and consistency without opening a training world."""
from pathlib import Path
import json,sys,hashlib,torch
import numpy as np
from training.nedo_fb.protocol import read,CONFIG
from training.nedo_fb.model import load_eval
from training.nedo_fb.archive import load_calibrated
from audit_progress import readlog
from compare import root,held,fixed
from results import read as artifact, write
expected={1000,6000,*range(10000,500001,10000)}
validation={6000,10000,*range(50000,500001,50000)}
def main():
    run=root/'run'
    logs=readlog()
    assert [z['step'] for z in logs]==[1,*range(100,500001,100)]
    assert {int(f.stem[8:]) for f in run.glob('weights_*.pt')}==expected
    checks={int(f.stem):artifact(f) for f in (root/'checks').glob('*.json')}
    assert set(checks)==validation and all(x['starts_match'] for x in checks.values())
    assert {int(f.stem) for f in (root/'audit').glob('*.json')}==expected
    ck=read(run/'checkpoint.pt')
    w=read(run/'weights_500000.pt')
    assert w['step']==ck['step']==500000 and w['init_seed']==ck['init_seed']==317
    assert all(torch.equal(v,ck['network'][k]) and torch.isfinite(v).all() for k,v in w['network'].items())
    steps={int(v['step']) for v in ck['optimizers']['adamw']['state'].values()}
    assert steps=={500000-sum(x['skipped_updates'] for x in logs)}
    assert all(x['batch_size']==16 and x['input_channels']==9 for x in [ck['protocol'],w['protocol']])
    final,k=load_eval(run/'weights_500000.pt','cpu')
    frozen,_=load_calibrated(root/'archive/old_500000.pt','bounded','cpu')
    assert len(final.state_dict())==len(frozen.state_dict())==24
    assert all((v.shape==frozen.state_dict()[key].shape) for key,v in final.state_dict().items())
    assert not any([final.tail_calibration,final.unit_calibration,final.protect_current,final.separate_local])
    assert held('old')[0]==held('500000')[0]
    for key in ('old','bounded','500000'):
        for ls in (False,True):
            assert fixed(key,ls) is not None
            f=root/'matched'/key/('long_ls.json' if ls else 'long.json')
            a=artifact(f)
            assert a['complete']==sum(x['valid'] for x in a['records'])
            assert a['complete']==600 or not a['records'][-1]['valid']
        for what in ('gradients','response'):
            assert artifact(root/what/(key+'.json'))
        assert artifact(root/'scale_audit'/key/'summary.json')
    sync=artifact(root/'relay.json')
    assert sync==dict(train=500000,val=500000,sphere=500000)
    data=dict(steps=k,adam_steps=steps.pop(),files=len(expected),checks=len(checks),log_entries=len(logs),
        capture_logs=sum(x['captured'] for x in logs),protocol=CONFIG.version,parameters=sum(p.numel() for p in final.parameters()),
        sha256=hashlib.sha256((run/'weights_500000.pt').read_bytes()).hexdigest(),relay=sync)
    write(root/'verified.json',data)
    print(data)
if __name__=='__main__':main()
