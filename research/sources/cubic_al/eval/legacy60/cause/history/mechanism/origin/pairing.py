import numpy as np,pandas as pd,glob
def run(prefix):
 x=pd.concat([pd.read_csv(f) for f in glob.glob(prefix+'_*.csv')]);x=x[x.step>=50]
 p=x.pivot(index='step',columns='label',values='gain')
 print(p.round(3).iloc[2::4].to_string())
 p.to_csv(prefix+'_table.tsv',sep='\t')
 t=p.dropna()
 q=[]
 for j,k in enumerate(['input','direction','scale']):
  b={l:t[l[:j]+'C'+l[j+1:]]-t[l] for l in t.columns if l[j]=='F' and l[:j]+'C'+l[j+1:] in t}
  if b:
   v=pd.DataFrame(b)
   print(k,'matched pairs',v.mean().round(4).to_dict(),'ATE',round(v.mean().mean(),4),'final',round(v.iloc[-1].mean(),4))
   q.append(v.mean(axis=1).rename(k))
 if q:pd.concat(q,axis=1).to_csv(prefix+'_effects.tsv',sep='\t')
if __name__=='__main__':
 import sys
 for prefix in sys.argv[1:]:run(prefix)
