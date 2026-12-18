import csv,numpy as np,sys
data=list(csv.DictReader(open(sys.argv[1])))
for hz in [30,60,120,240,300,480]:
 def sel(method,ctx,stiff=1):
  return [r for r in data if int(r['hz'])==hz and int(r['context'])==ctx and r['method']==method and abs(float(r['stiffness_multiplier'])-stiff)<1e-8]
 def med(rows,k='mm50'):return np.median([float(r[k]) for r in rows]) if rows else float('nan')
 t=sel('net',hz)
 if not t:continue
 print(hz,len(t),*[round(med(t,k),6) for k in ['kappa','mm10','mm20','mm30','mm50']],sum(float(r['mm50'])>max(.1,.8*float(r['mm20'])) for r in t),*[round(med(sel('net',c)),6) for c in (60,300)],round(med(sel('net',hz,(hz/300)**2)),6),round(med(sel('pcg',hz)),7))
