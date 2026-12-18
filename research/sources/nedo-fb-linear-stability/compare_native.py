"""Compare trial metrics with unchanged weights, matched states, and separate runs."""
from results import *
def samples(a):
    if a=='raw':
        base=P('matched/raw')
        paths=[base/f'held-{s}.json' for s in (317,7421,2511)]
        if not all(f.is_file() for f in paths):
            paths=[P(f'../nedo-fb-response-b16-stable/corrected/matched/old/holdout_{s}.json') for s in (317,7421,2511)]
        fixed=json.load(open('../nedo-fb-response-b16-stable/corrected/matched/old/fixed.json'))['records']
    else:
        base=P('jobs')/a
        paths=[base/'validation'/s/'500000.json' for s in ('','seed7421','seed2511')]
        fixed=list(csv.DictReader(open(base/'sphere'/'weights_500000.csv')))
    held={}
    for p in paths:
        data=json.load(p.open())
        for r in data['records']:
            if r['outer']==50 and r['valid']:
                key=data['seed'],r['family'],r['clip'],r['frame'],r['fingerprint'],r['target_sha']
                held[key]=r
    sphere={int(r['frame']):r for r in fixed if int(r['outer'])==15 and str(r['valid'])=='True'}
    return held,sphere
if __name__=='__main__':
    rows=[]
    baseline=samples('raw')
    for a in ['raw','half','both']:
        for n,ds,old in zip(('held','fixed'),samples(a),baseline):
            assert len(ds)==len(old) and set(ds)==set(old)
            for m in ('force_rms_N','net_N','soc_J'):
                v=[float(r[m]) for r in ds.values()]
                wins=sum(float(ds[k][m])<float(old[k][m]) for k in ds)
                rows.append(dict(arm=a,test=n,quantity=m,count=len(ds),p50=pct(v),p90=pct(v,.9),worst=max(v),better_than_old=wins))
                if m=='force_rms_N':print(a,n,[round(pct(v,p),6) for p in [.5,.9,1.]],wins)
    save('paired_fixed.csv',rows)
    rows=[]
    for a in ['raw','half']:
        runs=sorted(P(f'matched/{a}').glob('rotation-*.json'))
        for f in runs:
            d=json.load(f.open())
            rr=d['records']
            assert d['model_source']==a and d['frames_requested']==600 and d['protocol']['eval_iterations']==15
            ok=[x for x in rr if x['valid']]
            rec=dict(arm=a,run=f.stem,device=d['device'],frames=len(ok),seconds=d['elapsed'],angle=ok[-1]['angle_deg'] if d['complete'] else None,**{f'{m}_p{q}':pct([r[m] for r in ok],q/100) for m in ('force_rms_N','net_N','soc_J') for q in (50,90)})
            rows.append(rec)
            print(a,f.stem,rec['frames'],*[round(rec[k],5) if rec[k] is not None else None for k in ('angle','force_rms_N_p50','force_rms_N_p90','net_N_p50','soc_J_p50')])
    save('paired_long.csv',rows)
