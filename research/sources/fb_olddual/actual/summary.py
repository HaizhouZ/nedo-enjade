exec(open('actual/report.py').read().split('for m in')[0])
V=np.array([[float(x) for x in l.split()[1:]] for l in open('actual/log') if l.startswith('vec ')])
print('alphas',np.unique(V[:,2],return_counts=True),V[:,-1].max())
for m in [300,160]:
 for j in [1,5,15,0]:
  def rows(a):return np.sort(a[((a['outer']==j)|(j==0))],order=['frame','outer'])
  g=rows(G[G['model']==m])
  def sel(v):return rows(D[(D['model']==(160 if v in ("pc","native") else m))&(D['variant']==v)])
  a=sel('nn');print('method',m,j,len(a))
  for v in ['nn','N','T','NT','pc','native']:
   r=sel(v);print(v,' '.join(f'{np.median(r[k]):.5g}' for k in ['nfb','tfb','gap','load','rhs']),*[int(sum(r[k]<a[k])) for k in ['nfb','tfb','gap','rhs']])
  for key,field in [('n','n2'),('t','t2'),('d','gap')]:
   print(key,'cos full contact',np.round([np.median(g[key+'_'+k]) for k in ['full','contact']],4),'native +/-',sum(sel('plus')[field]<sel('minus')[field]),'vs raw',sum(sel('plus')[field]<a[field]),'median %',round(100*np.median(1-sel('plus')[field]/a[field]),2))
for j in [1,5,15,0]:
 mask=(V[:,1]==j) if j else np.ones(len(V),bool);mask&=V[:,2]<1
 print('reduced',j,sum(mask))
 for v in ['pc','native']:
  t=D[(D['model']==160)&(D['variant']==v)][mask]
  print(v,*[round(np.median(t[k]),5) for k in ['nfb','tfb','gap','rhs']])
