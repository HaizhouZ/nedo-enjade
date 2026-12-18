from pathlib import Path
import json
import numpy as np

out={}
frames=None
for tag in ['0','0.001']:
    d=Path('lambda-'+tag)
    if not (d/'train.jsonl').exists():continue
    logs=[json.loads(line) for line in (d/'train.jsonl').open() if line.endswith('\n')]
    if not logs:continue
    x=np.fromfile(d/'coefficients.bin',dtype='f').reshape(-1,6)
    samples=np.diff([0]+[r['step'] for r in logs])
    sec=sum(n/r['steps_per_s'] for n,r in zip(samples,logs))
    steps=logs[-1]['step']
    stats=out[tag]=dict(step=steps,elapsed=sec,speed=steps/sec,valid=len(x)/(8*steps),
        grad_median=np.median([r['grad_norm'] for r in logs]),
        grad_max=max(r['grad_norm'] for r in logs),
        warm_median=np.median([r['steps_per_s'] for r in logs if r['step']>100 and r['step']%600!=100]))
    for title,z in [('all',x),('last',x[-min(len(x),8000):])]:
        if not len(z):continue
        stats[title]=dict(n=len(z),median=np.median(z,axis=0).tolist(),p90=np.percentile(z,90,axis=0).tolist(),
             negative=np.mean(z[:,0]<0),close=np.mean(z[:,1]<.25))
    for name in ['val_006000','direct']:
        f=d/(name+'.json')
        if not f.exists():continue
        data=json.loads(f.read_text())
        assert data['direct']==(name=='direct')
        assert float(data['protocol']['penalty'])==float(tag)
        panel={}
        for r in data['records']:
            if 'clip' not in r:continue
            panel.setdefault((r['family'],r['clip'],r['frame']),[]).append(r)
        if frames is None: frames=set(panel)
        assert set(panel)==frames and len(frames)==9
        allgood=[r for rows in panel.values() for r in rows if r['valid']]
        final={k[0]:rows[-1]['force_rms_N'] for k,rows in panel.items() if rows[-1].get('valid') and rows[-1]['outer']==15}
        a=np.array([r['alpha'] for r in allgood])
        stats[name]=dict(complete=len(final),median=np.median(list(final.values())) if final else None,
              median_error=np.median(abs(a-1)),median_beta=np.median([abs(r['beta']) for r in allgood]),
              near_one=np.mean(abs(a-1)<.25),negative=np.mean(a<0),
              median_proposal_um=1e6*np.median([r['proposal_rms_m'] for r in allgood]),
              median_applied_um=1e6*np.median([r['moved_rms_m'] for r in allgood]),
              median_correction_um=1e6*np.median([r['correction_rms_m'] for r in allgood]),
              force=final,failed={k[0]:[rows[-1]['outer'],rows[-1].get('status')] for k,rows in panel.items() if not rows[-1]['valid']})
    print(tag,steps,round(stats['speed'],2),'valid',round(stats['valid'],4),'grad',round(stats['grad_median'],2),'warm_median',round(stats['warm_median'],1))
    for key in ['all','last']:
        p=stats.get(key)
        if p:print(key,'alpha,err,|beta|,proposal,step,corr', ['%.3g'%v for v in p['median']],'neg %.3g near1 %.3g'%(p['negative'],p['close']))
    for name in ['val_006000','direct']:
        if name in stats:print(name,stats[name])
if len(out)==2:
    for name in ['val_006000','direct']:
        if all(name in d for d in out.values()):
            a,b=[d[name]['force'] for d in out.values()]
            keys=sorted(a.keys()&b.keys())
            print(name,'matched',len(keys),'wins',sum(b[k]<a[k] for k in keys),'medians',[np.median([d[k] for k in keys]) for d in [a,b]] if keys else None)
Path('summary.json').write_text(json.dumps(out,indent=2,default=float))
