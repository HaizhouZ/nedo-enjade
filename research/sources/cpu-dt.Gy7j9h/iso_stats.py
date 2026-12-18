import numpy as np,csv
a=list(csv.DictReader(open('isolate.csv')))
for k in ['1','20','50','100']:
 for mode,hz in dict.fromkeys((x['mode'],x['hz']) for x in a):
  b=np.array([[float(r[t]) for t in ['mm','translation','shape','force','kappa']] for r in a if (r['mode'],r['hz'],r['k'])==(mode,hz,k)])
  print(k,hz,mode,len(b),*['%.5g'%v for v in np.median(b,0)])
