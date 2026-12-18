from split import *
# Increase clearance only for initially unloaded crossings, with the trial stencil fixed.
out=[]
for label in ['FFF','CCC']:
 g,s,x,j=get(label,'F')
 ix=(x[:,4]>0)&(x[:,12]!=0)
 s=s[ix];x=x[ix]
 p=x[:,2];p0=p+x[:,10:13].sum(1)
 take=(p0<=0)&(x[:,3]==0)&(p>0)
 z=x[take].copy();ss=s[take];ll=z[:,3];pp=z[:,2].copy()
 assert not z[:,8].any()
 part=t[t.traj==label]
 for name,func in [('F',F),('C',C)]:
  z[:,2]=pp
  ref=func(z,ll)
  for um in [1,5,10,25,50,100,1e6]:
   z[:,2]=p0[take]-um*1e-6
   assert not func(z,ll).any()
   z[:,2]=pp-um*1e-6
   diff=np.bincount(ss,-(func(z,ll)-ref)*z[:,12],minlength=len(g))
   base=part[name].to_numpy()
   out.append((label,name,um,len(g),*compare(base,base+diff)))
df=pd.DataFrame(out,columns='source law um n shrink_to_grow grow_to_shrink net'.split())
df.to_csv('gap.csv',index=False)
print(df.groupby(['law','um']).sum(numeric_only=True))
