import json, numpy as np
from pathlib import Path
dirs = [Path('lambda-0'),Path('lambda-0.001')]
def load(d,k):
    return json.loads((d/k).read_text())
cfg=[load(d,'protocol.json') for d in dirs]
assert [k for k in cfg[0] if cfg[0][k]!=cfg[1][k]]==['penalty']
first=[json.loads((d/'train.jsonl').open().readline()) for d in dirs]
assert first[0]['median_alpha']==first[1]['median_alpha']
for d in dirs:
    x=np.fromfile(d/'coefficients.bin',dtype='f').reshape(-1,6)
    log=list(map(json.loads,(d/'train.jsonl').open()))
    count=(np.diff([0]+[r['step'] for r in log])*8*np.array([r['backprop_fraction'] for r in log])).round().astype(int)
    assert len(x)==sum(count)
    print(d,len(x),'of',8*log[-1]['step'])
    print('alpha abs error quartiles',np.quantile(x[:,1],[0.25,.5,.75,.90,.99]))
    print('raw direction RMS quartiles',np.quantile(x[:,3]*1.e6,[.25,.5,.75]))
    print('within .25 of 1',np.mean(np.abs(x[:,0]-1)<.25))
    start=count[:-10].sum()
    print('last 1000 steps',np.quantile(x[start:,1],[.5,.9]),np.mean(x[start:,1]<.25))
    print('step/s',log[-1]['step']/sum(n/r['steps_per_s'] for n,r in zip(np.diff([0]+[r['step'] for r in log]),log)))
if all((d/'direct.json').exists() for d in dirs):
    for f in ['val_006000.json','direct.json']:
        frames=[{(r['family'],r['frame'],r['outer']):r for r in load(d,f)['records'] if r.get('valid')} for d in dirs]
        common=sorted(set(frames[0]) & set(frames[1]))
        for keys in (common,[k for k in common if k[2]==1]):
            print(f,len(keys))
            for key in ['alpha','correction_rms_m','proposal_rms_m','moved_rms_m','force_rms_N']:
                print('abs alpha error' if key=='alpha' else key, [float(np.median([abs(x[k][key]-1) if key=='alpha' else x[k][key] for k in keys])) for x in frames])
