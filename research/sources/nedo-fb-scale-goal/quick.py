from pathlib import Path
import json,statistics as st
def read(name,hz):
 return { (seed, r['family']): r for seed in (317,7421,2511) for p in [Path(name)/('' if seed==317 else f"seed{seed}")/f'hz{hz}.json'] if p.exists() for r in json.loads(p.read_text())['records']  }
if __name__=='__main__':
 for hz in (480,300,120,60,30):
    print('HZ',hz)
    a=read('robustlocal',hz)
    for name in ('legacy','plain','initiallocal','local2','robustlocal','robustlocal/long50'):
        b=read(name,hz)
        paired=[(a[k]['force_rms_N'],r['force_rms_N']) for k,r in b.items() if r['valid'] and a[k]['valid']]
        if paired:
            print(name,len(paired),sum(i<j for i,j in paired),'diffIdent',sum((r['fingerprint'],r['target_sha'])!=(a[k]['fingerprint'],a[k]['target_sha']) for k,r in b.items()),*[f'{x:.4g}' for x in (st.median(i for i,j in paired),st.median(j for i,j in paired),max(j for i,j in paired))])
 print('tail')
 for k,r in read('robustlocal',30).items():
    print(k[0],k[1],r['frame'],*[f"{read(name,30).get(k,{}).get('force_rms_N',-1):.3g}" for name in ('legacy','plain','initiallocal','local2','robustlocal','robustlocal/long50')])
