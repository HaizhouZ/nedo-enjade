import numpy as np
D=np.genfromtxt('actual/metrics.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
G=np.genfromtxt('actual/grad.csv',delimiter=',',names=True)
print(len(D),len(G),np.quantile(G['match'],[0,.5,1]),np.quantile(G['err'],[0,.5,.95,1]))
for m in [300,160]:
 for j in [1,5,15,0]:
  def rows(a):return np.sort(a[((a['outer']==j)|(j==0))],order=['frame','outer'])
  g=rows(G[G['model']==m])
  def sel(v):return rows(D[(D['model']==(160 if v in ("pc","native") else m))&(D['variant']==v)])
  a=sel('nn');print('method',m,j,len(a),'dN dT',np.median(g['dn']),np.median(g['dt']))
  for v in ['nn','N','T','NT','pc','native']:
   r=sel(v);print(v,np.round([np.median(r[k]) for k in ['nfb','tfb','gap','load','rhs']]+[r['gap'].mean()],5),[sum(r[k]<a[k]) for k in ['nfb','tfb','gap','rhs']])
  for key,n in [('n','n2'),('t','t2'),('d','gap')]:
   print(key,'cos full contact pc',np.round([np.median(g[key+'_'+k]) for k in ['full','contact','pc']],4),'pos',sum(g[key+'_dot']>0),'native2/5',*[sum(sel('plus'+s)[n]<sel('minus'+s)[n]) for s in ['','5']],'agree',sum((sel('plus')[n]<sel('minus')[n])==(g[key+'_dot']>0)),'check',np.max(abs(a[n]-g[key+'_val'])))
