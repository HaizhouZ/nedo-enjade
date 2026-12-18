from pathlib import Path
import numpy as np,pandas as pd
bad=np.isin(np.arange(605,1201,10),[745,805,825,845,855,1075,1095,1195])
a=bad.astype(float)/8;b=(~bad).astype(float)/52
def metrics(g):
 g=(g+g.T)*.5
 n=np.diag(g)
 cos=g/np.sqrt(np.outer(n,n)).clip(1.e-20)
 return [np.median(cos[bad][:,~bad]),a@g@b/np.sqrt((a@g@a)*(b@g@b)),np.sqrt((a-b)@g@(a-b)/((a+b)@g@(a+b)))*100,np.linalg.eigvalsh(g)[-1]/np.trace(g),np.trace(g)]
rows=[]
for p in sorted(Path('.').glob('isolated_*.npz')):
 d=np.load(p)
 m={k:d[k] for k in d if k.startswith(('K_','G_','rep_','param_')) and not k.startswith('K_local')}
 loc=[d[k] for k in d if k.startswith('K_local')]
 if loc:
  m['local_combined']=sum(loc)
  print('local 32',np.quantile(np.array([metrics(g) for g in loc]),[.25,.5,.75],axis=0))
 for key in ['input_encoder','blocks.0.norm1','blocks.0.norm2','blocks.0.projection','blocks.0.mlp','output_norm','scale_head']:
  m['block_'+key]=sum(v for k,v in m.items() if k.startswith('param_'+key))
 for key,g in m.items():
  if np.trace(g)<1.e-15:continue
  rows.append([p.stem[9:],key,*metrics(g),np.trace(g)/np.trace(m['K_natural'])*100])
r=pd.DataFrame(rows,columns='model path sample_cos group_cos contrast_pct first trace fraction_pct'.split())
r.to_csv('isolation.csv',index=False)
print(r[(r.model=='F500000')&~r.path.str.startswith('param')].drop(columns=['model','trace']).round(4).to_string(index=False))
print(r[r.path.isin(['K_natural','linear_read','G_natural','K_weighted','K_top','K_top_perm','K_cut_neigh','K_skip_both','block_scale_head'])].pivot(index='path',columns='model',values='contrast_pct').round(2))
