from pathlib import Path
import numpy as np
import sys,csv,json
root=Path('corrected')
names=('force_rms_N','net_N','soc_J')
def fixed(tag,ls=False):
    if tag in ('old','calibrated','bounded','bounded100','unit','separate','current') or ls:
        p=root/'matched'/tag/('fixed_ls.json' if ls else 'fixed.json')
        if not p.is_file():return
        a=json.loads(p.read_text())['records']
    else:
        p=root/'sphere'/f'weights_{tag}.csv'
        if not p.is_file():return
        with p.open() as f:a=list(csv.DictReader(f))
    assert set(int(x['frame']) for x in a)==set(range(605,1201,10))
    assert max(float(x['max_init_error_m']) for x in a)<1.e-6
    return {(int(x['frame']),int(x['outer'])):x for x in a if x['valid'] in (True,'True')}
def held(tag):
    d={};h={}
    for seed in (317,7421,2511):
        if tag in ('old','calibrated','bounded','bounded100','unit','separate','current'):p=root/'matched'/tag/f'holdout_{seed}.json'
        else:p=root/'validation'/('' if seed==317 else 'seed'+str(seed))/f'{tag}.json'
        if not p.is_file():return
        y=json.loads(p.read_text());assert y['iterations']==50 and y['seed']==seed
        for x in y['records']:
            key=(seed,x['family'])
            h[key]=(x['clip'],x['frame'],x['fingerprint'],x['target_sha'],x['hz'])
            if x['valid']:d[key,x['outer']]=x
    assert len(h)==27
    return h,d
def compare(old,now,t):
    a={k[0]:v for k,v in old.items() if k[1]==t}
    b={k[0]:v for k,v in now.items() if k[1]==t}
    keys=sorted(a.keys()&b.keys())
    stats=dict(iteration=t,n_old=len(a),n_new=len(b),paired=len(keys))
    for label in names:
        def read(tab,ids):return np.array([float(tab[i][label]) for i in ids])
        x,y=read(a,keys),read(b,keys)
        stats[label]=dict(old=None,new=None,improved=int((y<x).sum()))
        if keys:
            stats[label].update(old=np.percentile(x,[50,90]).tolist(),new=np.percentile(y,[50,90]).tolist())
        if b:stats[label]['all_valid']=np.percentile(read(b,sorted(b)),[50,90]).tolist()
    return stats
def long(tag,ls):
    file=root/'matched'/tag/('long_ls.json' if ls else 'long.json')
    if not file.exists():return
    data=json.load(file.open())
    rows=[r for r in data['records'] if r['valid']]
    assert [r['frame'] for r in rows]==list(range(601,601+len(rows)))
    return dict(n=len(rows),angle=rows[-1]['angle_deg'] if rows else None,
                **{k:np.percentile([x[k] for x in rows],[50,90]).tolist() for k in names if rows})
def run(tag):
    result={}
    y=held(tag)
    ref=held('old')
    if y:
        assert ref[0]==y[0]
        for t in (15,50):result[f'held{t}']=compare(ref[1],y[1],t)
    for ls in [False,True]:
        s='_ls' if ls else ''
        x=fixed(tag,ls)
        if x is not None:
            for t in (1,5,15):result[f'fixed{t}'+s]=compare(fixed('old',ls),x,t)
        z=long(tag,ls)
        if z:result['long'+s]=z
    for label in ('response','scale_audit'):
        path=root/label/(tag+'.json') if label=='response' else root/label/tag/'summary.json'
        if path.exists():result[label]=json.load(path.open())
    dest=root/'comparisons'
    dest.mkdir(exist_ok=True)
    (dest/f'{tag}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for key,val in run(tag).items():
            if key.startswith('long'):
                print(tag,key,val['n'],round(val['angle'] or 0,2),*[tuple(float('%.4g'%i) for i in val[k]) for k in names if k in val])
            elif key.startswith(('held','fixed15')):
                print(tag,key,val['n_new'],val['paired'],*[(float('%.4g'%val[k]['old'][0]),float('%.4g'%val[k]['new'][0]),val[k]['improved']) for k in names if val[k]['new']])
