from pathlib import Path
import csv,json,numpy as np
p=Path(__file__).parent/'learning'
rows={(int(r['frame']),int(r['hz']),int(r['k']),r['method']):{k:float(v) for k,v in r.items() if k!='method'} for r in csv.DictReader(open(p/'paired.csv'))}
med=np.median
keys=[(i,h,k) for i,h,k,m in rows if m=='frozen']
print('Total',len(keys))
def paired(label,items):
    def get(col,m='frozen'):return np.array([rows[*x,m][col] for x in items])
    print(label,'N',len(items),'cos',round(med(get('cos')),4),'neg',sum(get('cos')<0))
    for m in ('frozen','jac','block','newton'):
        win=get('gain',m)>get('gain')
        future=get('future_mm',m)<get('future_mm')
        print(m,*(round(med(get(k,m)),6) for k in ('capture','post_mm','future_mm')),'beat GNN gain/future/both/GNN wins gain loses future',sum(win),sum(future),sum(future&win),sum(future&~win))
paired('all',keys)
for label,fn in [('30/60',lambda i,h,k:h<=60),('30/60 late',lambda i,h,k:h<=60 and k>20),('30/60 first',lambda i,h,k:h<=60 and k==1),('low kappa',lambda i,h,k:rows[i,h,k,'frozen']['kappa']<200),('high kappa',lambda i,h,k:rows[i,h,k,'frozen']['kappa']>1000)]:
 paired(label,[x for x in keys if fn(*x)])
with open(p/'gradient_groups.csv','w') as f:
 w=csv.writer(f);w.writerow(['group','step','n','median_cos','negative'])
 for label,fn in [(str(hz),lambda x,y=hz:x['hz']==y) for hz in (30,60,120,240,300,480)]+[('kappa<200',lambda x:x['kappa']<200),('200-1000',lambda x:200<=x['kappa']<=1000),('kappa>1000',lambda x:x['kappa']>1000)]:
  for k in (1,10,21,40):
   c=np.array([rows[*x,'frozen']['cos'] for x in keys if x[-1]==k and fn(rows[*x,'frozen'])])
   w.writerow([label,k,len(c),med(c),sum(c<0)])
for j in (0,1):
 t=list(map(json.loads,open(p/'imitate.jsonl')))
 for it in sorted({x['it'] for x in t}):
  c=[x['cos'] for x in t if x['holdout']==j and x['it']==it]
  print('imitation',j,it,med(c),med(np.abs(c)))
for f in sorted(p.glob('*_0_30.jsonl')):
 for r in map(json.loads,open(f)):
  if r['corrections'] in (0,150,1500):print(f.stem,r['updates'],*[round(r['mm'+str(k)],6) for k in (1,10,20,30,50)],r['Q50'])
