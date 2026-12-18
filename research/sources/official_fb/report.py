from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
curves={}
for name,v in zip(['PCG100 + LS','Previous FB, exact SMCG','Previous FB, learned step'],json.load(open('../fb_sphere/exact/720.json'))+json.load(open('../fb_sphere/head/720.json'))):
    curves[name]=np.array([v['initial'],*v['curve']])
for p in sorted(Path('eval').glob('*.json')):
    curves[f'Official GNN + FB, {int(p.stem)//1000}k']=np.array(json.load(p.open())['curve'])
fig,ax=plt.subplots(figsize=(9,5.1),layout='constrained')
with open('eval/summary.csv','w') as f:
    writer=csv.writer(f);writer.writerow(['method','iterations',0,15,30,50,100,200,'median151-200'])
    for i,(name,r) in enumerate(curves.items()):
        assert abs(r[0]-.009309077635407448)<1e-6
        row=[name,len(r)-1,*[r[k] if k<len(r) else '' for k in (0,15,30,50,100,200)],np.median(r[151:]) if len(r)==201 else '']
        writer.writerow(row);print(*row)
        if i<3 or name.endswith(' 500k'):
            ax.semilogy(r,label=name,c=['#374679','#cd662b','#a29a95'][i] if i<3 else '#008576',lw=1.5 if i<3 else 2)
ax.set(xlabel='Outer iteration',ylabel='Free-vertex RHS RMS',title='Five-layer rotating sphere     /     enjade FB     /     300 Hz     /     frame 720')
ax.legend(frameon=False);ax.grid(alpha=.2)
fig.savefig('eval/comparison.png',dpi=155)
with open('eval/curves.csv','w') as f:
    w=csv.writer(f);w.writerow(['iteration',*curves])
    for j in range(201):w.writerow([j,*[r[j] if j<len(r) else '' for r in curves.values()]])
