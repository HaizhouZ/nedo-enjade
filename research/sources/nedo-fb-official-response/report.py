"""Rebuild the summary from the saved trial states. No Torch, simulation or network required."""
from pathlib import Path
import json,csv
from stats import rows,array,med,np
from summarize import held

def metrics(v, keys):
    return {k:[float(a) for a in np.percentile(array(v,k),[50,90])] for k in keys}
def fixed(ck,mode,variant):
    suffix=('frozen' if variant=='baseline' else 'named_'+variant) if mode=='mesh' else variant
    x=rows(f'data/{mode}_{ck}_{suffix}.csv')
    assert [(int(a['frame']),int(a['t'])) for a in x]==[(j,t) for j in range(605,1201,10) for t in range(1,16)]
    assert np.all(array(x,'valid')==1)
    return x
def summarize():
    out=dict(probes={},trials={},rotation={},validation={})
    steps=[]
    for sc in ('mesh','plane'):
        data=rows('data/paired.csv')
        weak=rows('data/weak_final.csv')
        def part(source,tag):
            return sorted([v for v in source if v['variant']==tag and v['scene']==sc],key=lambda v:(int(v['frame']),int(v['t'])))
        ref=part(data,'baseline')
        stuck=array(ref,'fixed_um')==0
        for tag in ('baseline','cold6','algebraic6','leaky6'):
            a=part(data,tag);w=part(weak,tag)
            for v in [a,w]:
                assert len(v)==180 and [(x['frame'],x['t']) for x in v]==[(x['frame'],x['t']) for x in ref]
            sel=array(w,'peak_share')>=.25
            out['probes'][sc+'_'+tag]=dict(
                frozen_rms_zero=int((array(a,'fixed_um')==0).sum()),
                recomputed_rms_zero=int((array(a,'full_um')==0).sum()),
                frozen_rms_change_um=med(a,'fixed_um'),frozen_rms_change_on_stuck_um=float(np.median(array(a,'fixed_um')[stuck])),
                full_change_um=med(a,'full_um'),along_negative_gradient=int((array(a,'signed_um')<0).sum()),
                dominated_n=int(sel.sum()),weak_response_retention=float(np.median(array(w,'dy2_um')[sel]/array(w,'dy_um')[sel])),
                weak_drift_um=float(np.median(array(w,'shift_um')[sel])))
    for ck in (490000,500000):
        for mode in ['train','mesh']:
            base=fixed(ck,mode,'baseline')
            for tag in ['baseline','control4','pair4','both4','cold6','cold8','algebraic6','leaky6']+(['original_start'] if ck==500000 else []):
                v=fixed(ck,mode,tag)
                rec={}
                if mode=='train':
                    rec.update(peak_lt_002=int((array(v,'peak_slope')<.02).sum()),
                       scale_lt_1e4_first=int((array(v[::15],'vjp_scale')<.0001).sum()),
                       abs_peak_logit_grad_first=med(v[::15],'logit_peak'),
                       scale_weight_grad_first=med(v[::15],'weight_scale'),
                       max_vjp_error=float(array(v,'mismatch').max()))
                else:
                    rec.update(alpha_full=int((array(v,'alpha')==1).sum()),alpha_zero=int((array(v,'alpha')==0).sum()))
                for j in range(1,16):
                    a=v[j-1::15];b=base[j-1::15]
                    compare={k:int((array(a,k)<array(b,k)).sum()) for k in ['force','net','soc']}
                    row=dict(ckpt=ck,mode=mode,tag=tag,outer=j)
                    for key,(p50,p90) in metrics(a,('force','net','soc')).items():
                        row[key+'_p50']=p50;row[key+'_p90']=p90;row[key+'_improved']=compare[key]
                    steps.append(row)
                rec.update(row)
                out['trials'][f'{ck}_{mode}_{tag}']=rec
        for tag in ['baseline','cold6','cold8','leaky6','algebraic6']+(['control4','both4','pair4'] if ck==500000 else []):
            path=Path('long')/tag
            z=np.load(path/f'{ck}_trial.npz')
            status=json.load((path/f'{ck}_status.json').open())
            assert status['error'] is None and np.array_equal(z['frames'],np.arange(601,1201))
            y=np.column_stack([z['residual_N'],z['soc_J'].sum(1)])
            assert np.isfinite(y).all()
            out['rotation'][f'{ck}_{tag}']=dict(angle_deg=float(z['angle_deg'][-1].mean()),force_net_soc_p50_p90=np.percentile(y,[50,90],axis=0).tolist())
    ref=held('baseline')
    for tag in ['baseline','control4','cold6','cold8','leaky6','algebraic6']:
        source=held(tag)
        for i in ref:
            assert all(source[i][1][k]==ref[i][1][k] for k in ('clip','frame','fingerprint','target_sha','hz'))
        for j in (15,50):
            valid={i for i,v in source.items() if v.get(j,{}).get('valid')}
            paired=sorted(i for i in valid if ref[i].get(j,{}).get('valid'))
            a,b=[[d[i][j] for i in paired] for d in (source,ref)]
            keys=['force_rms_N','net_N','soc_J']
            out['validation'][f'{tag}_{j}']=dict(valid=len(valid),paired=len(paired),stats=metrics(a,keys),
                improved={k:int((array(a,k)<array(b,k)).sum()) for k in keys})
    Path('data/summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with open('data/curves.csv','w') as handle:
        w=csv.DictWriter(handle,fieldnames=list(steps[0]));w.writeheader();w.writerows(steps)
    print('Verified fixed trials, continuous frames, and holdout fingerprints.',len(steps),'curve rows')
if __name__=='__main__':summarize()
