import json,numpy as np,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8.8,4.7),layout='constrained')
values={}
for name,color,r in zip(['enjade PCG100 + LS','FB + exact SMCG','FB + learned step'],['#364d83','#017b79','#d45b25'],json.load(open('exact/720.json'))+json.load(open('head/720.json'))):
 a=np.array([r['initial'],*r['curve']],float)
 print(name,r['ok'],r['n'],[float('%.4g'%a[i]) for i in [0,15,20,50,100,150,200] if i<len(a)],'windows', [float('%.4g'%np.median(a[i-49:i+1])) for i in [100,150,200] if i<len(a)])
 values[name]=a
 ax.semilogy(a,color=color,label=name,lw=1.8)
ax.grid(alpha=.22);ax.set(xlabel='Outer iteration',ylabel='Free-vertex RHS RMS',title='Five-layer rotating sphere   /   enjade FB   /   300 Hz   /   frame 720')
ax.legend(frameon=False);fig.savefig('sphere.png',dpi=155)
with open('sphere.csv','w') as f:
 w=csv.writer(f);w.writerow(['iteration',*values])
 for j in range(201):w.writerow([j,*[v[j] if j<len(v) else '' for v in values.values()]])
