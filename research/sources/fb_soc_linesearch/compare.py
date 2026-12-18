import csv,numpy as np
from pathlib import Path
base=Path('../fb_soc_schur')
models={'off':base,'on':Path('.'),'PCG':Path('.')}
for name,path in models.items():
 pcg=name=='PCG'
 d=np.load(path/'fixed60'/('contact.npz' if pcg else 'soc.npz'))
 vals=[]
 for k in range(605,1201,10):
  L,ft,R,g,phi,v,tphi,P,gap,c,ct=d[f"{k}_{0 if pcg else 'multisecant'}_15"].T
  cap=R@v
  vals.append([L.sum(),cap/R.sum(),100*gap.sum()/cap,100*np.abs(gap).sum()/cap,np.sqrt(np.mean(phi**2))*1e6])
 print(name,'absolute gap p90 and max %',np.percentile(np.array(vals)[:,3],[90,100]))
 print(name,'fixed60 medians: load N, slip m/s, signed gap %, absolute gap %, FB um',np.median(vals,axis=0))
 if not pcg:
  a=[float(r['merit_J']) for r in csv.DictReader(open(path/'fixed60/full.csv')) if r['round']=='15' and r['model']=='soc']
  assert len(a)==60
  print(name,'median merit mJ',np.median(a)*1000)
if not Path('eval/fbsoc_settled.npz').exists():quit()
datasets={n:np.load(p/('rollout/PCG5x8_settled.npz' if n=='PCG' else 'eval/fbsoc_settled.npz')) for n,p in models.items()}
ends={n:len(d['stats'])-int(str(d['error'])!='null') for n,d in datasets.items()}
for n,d in datasets.items():
 print(n,'last valid',ends[n],str(d['error']))
for end in sorted({min(990,min(ends.values())),min(1200,min(ends.values())),min(1200,ends['on'])}):
 for n,d in datasets.items():
  if end>ends[n] or end<=600:continue
  m=d['metrics'][600:end,-1,0].astype(float);s=m.sum(0)
  print(n,601,end,'load mean/peak, slip, signed gap %, ms/frame',m[:,1].mean(),m[:,1].max(),s[5]/s[1],100*(1+s[9]/(.6*s[5])),np.mean(d['ms'][601:end]))
