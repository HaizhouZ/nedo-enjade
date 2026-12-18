import pandas as pd,numpy as np,json
from pathlib import Path
def measure(stage='val'):
 rows=[]
 for tag in ['fb','prox']:
  data=pd.read_csv(stage+'_'+tag+'_fit.csv')
  frames=range(645,1201,60) if stage!='test' else range(615,1201,20)
  base=pd.DataFrame({k:dict(np.loadtxt('cache/'+tag+'_'+str(k)+'.txt')) for k in frames}).T
  if stage=='test':base.to_csv('baseline_'+tag+'.csv')
  for name,d in data.groupby('name'):
   f=Path('roll')/(stage+'_'+tag+'_'+name+'.csv')
   if not f.exists():continue
   a=pd.read_csv(f)
   if len(a)!=10*len(base):continue
   b=a.pivot(index='frame',columns='j',values='R')
   delta=np.abs(np.log(b/base[b.columns]))
   early=d.query('j<=15').score.mean()
   late=d.query('j>15').score.mean()
   e=delta.values.mean();hold=delta[[15,200]].values.mean()
   rank=.5*(early+late)-.3*e-.2*hold
   rows.append(dict(tag=tag,name=name,early=early,late=late,cos15=d.query('j<=15').cosine.mean(),cos=d.cosine.mean(),direction=d.score.mean(),curve=e,hold=hold,rank=rank,r15=b[15].median(),r200=b[200].median(),p90=b[200].quantile(.9),wins15=(b[15]<base[15]).sum(),wins200=(b[200]<base[200]).sum()))
 a=pd.DataFrame(rows).sort_values(['tag','rank'],ascending=[True,False])
 a.to_csv(stage+'_rank.csv',index=False)
 print(a[['tag','name','early','late','curve','hold','rank','r15','r200']].round(3).to_string(index=False))
 return a
if __name__=='__main__':measure()
