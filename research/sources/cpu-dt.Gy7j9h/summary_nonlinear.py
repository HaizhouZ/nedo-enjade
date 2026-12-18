from pathlib import Path
import csv,numpy as np
from collections import defaultdict
p=Path(__file__).parent
runs=defaultdict(list)
for r in csv.DictReader(open(p/'nonlinearity.csv')):
    a=(int(r['frame']),int(r['hz']),r['mode'],float(r['alpha']))
    runs[a].append(r)
ids=sorted({a[0] for a in runs if len(runs[a])==50 and a[1:]==(480,'matched_ctx300',1.)})
assert ids
def vals(hz,mode='physical',alpha=1.,key='mm'):
    if hz==300:mode='physical'
    return np.array([[float(r[key]) for r in runs[i,hz,mode,alpha]] for i in ids])
def mid(x):return float(np.median(x))
def window(x,lo,hi):return mid(np.nanmedian(x[:,lo-1:hi],axis=1))
out=[]
print('cases',ids)
for hz in [30,60,120,240,300,480]:
    for mode in ['physical','physical_ctx300','matched','matched_ctx300']:
        for alpha in ([0.,.25,.5,1.] if mode=='physical' else [0.,1.]):
            a=vals(hz,mode,alpha)
            eta=vals(hz,mode,alpha,'eta')
            rec=dict(hz=hz,mode=mode,alpha=alpha,kappa=mid(vals(hz,mode,alpha,'kappa_star')[:,0]),
                     mm10=mid(a[:,9]),mm20=mid(a[:,19]),mm30=mid(a[:,29]),mm50=mid(a[:,-1]),
                     plateau=int(((a[:,-1]>.1)&(a[:,-1]>.8*a[:,19])).sum()),
                     translation50=mid(vals(hz,mode,alpha,'translation_mm')[:,-1]),
                     shape50=mid(vals(hz,mode,alpha,'shape_mm')[:,-1]),
                     eta1=mid(eta[:,0]),eta1_5=window(eta,1,5),eta6_20=window(eta,6,20),eta21_50=window(eta,21,50))
            out.append(rec)
            if mode=='physical' and (hz in [30,60,300] or alpha in (0.,1.)):
                print(hz,alpha,*(f'{v:.5g}' for v in list(rec.values())[3:]))
    print('physical with ctx300, matched, matched ctx300',
          [round(mid(vals(hz,m)[:,-1]),8) for m in ('physical_ctx300','matched','matched_ctx300')])
    print('nonlinear worse',sum(vals(hz)[:,-1]>vals(hz,alpha=0)[:,-1]),'eta0max',np.nanmax(vals(hz,alpha=0,key='eta')))
with open(p/'nonlinear-summary.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
prev={(int(r['frame']),int(r['hz'])):float(r['mm50']) for r in csv.DictReader(open(p/'hyper.csv')) if r['method']=='net' and r['hz']==r['context'] and float(r['stiffness_multiplier'])==1.}
print('max difference from previous StVK',max(abs(float(v[-1]['mm'])-prev[i,h]) for (i,h,m,a),v in runs.items() if i in ids and m=='physical' and a==1))
