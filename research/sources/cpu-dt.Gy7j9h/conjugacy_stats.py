from pathlib import Path
import csv, numpy as np
from collections import defaultdict
p=Path(__file__).parent
g=defaultdict(list)
for r in csv.DictReader(open(p/'conjugacy/steps.csv')):
    g[int(r['frame']),int(r['hz']),r['method']].append({k:float(v) for k,v in r.items() if k!='method'})
ids=sorted({i for i,h,m in g if len(g[i,h,m])==50 and h==480 and m=='pcg'})
assert ids
base={(int(r['frame']),int(r['hz'])):float(r['mm']) for r in csv.DictReader(open(p/'nonlinearity.csv')) if r['mode']=='physical' and r['alpha']=='0.0' and r['k']=='50'}
print('cases',ids,'baseline max discrepancy mm',max(abs(g[i,h,'smcg'][-1]['mm']-base[i,h]) for i in ids for h in (30,60,120,240,300,480)))
def vals(h,m,k):return np.array([[r[k] for r in g[i,h,m]] for i in ids])
def med(x):return np.median(x)
out=[]
for h in (30,60,120,240,300,480):
    for m in ('smcg','exact1','exact5','exact_all','jac_smcg','pcg'):
        v=lambda k:vals(h,m,k)
        x=v('mm')
        final=x[:,-1]
        energy=v('energy')
        row=dict(hz=h,method=m,mm20=med(x[:,19]),mm50=med(final),shape50=med(v('shape')[:,-1]),
                 plateau=sum((final>.1)&(final>.8*x[:,19])),wins=sum(final<vals(h,'smcg','mm')[:,-1]),
                 energy50=med(energy[:,-1]),energy_wins=sum(energy[:,-1]<vals(h,'smcg','energy')[:,-1]))
        for k in ['lag1','lag2','lag3','lag4','lag5','lag8','lag10','lag15','lag20','overlap']:
            row[k]=med(np.median(v(k)[:,20:],axis=1))
        for band in ('translation','lowest','low','mid','high'):
            d=v(band+'_delta')[:,20:]
            row[band+'_grows']=med((d>energy[:,19:20]*1e-10).sum(1))
            row[band+'_added']=med(np.maximum(d,0).sum(1)/energy[:,19])
            row[band+'_frac']=med(v(band)[:,-1]/energy[:,-1])
        out.append(row)
        if h in (30,60,300) or m in ('smcg','exact_all','pcg'):
            print(h,m,*[f'{row[k]:.4g}' for k in ('mm20','mm50','shape50','wins','energy_wins','lag1','lag2','lag5','lag10','overlap','translation_grows','high_grows','high_added','translation_frac')])
with open(p/'conjugacy/summary.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
