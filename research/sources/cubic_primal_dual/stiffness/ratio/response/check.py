import numpy as np,pandas as pd
def law(p,l,q,w):
 c=q*100;s=np.minimum(1e-4,q*l);g=s-p;y=c*l
 r=np.hypot(g,y)
 rg=np.maximum(r,1e-50)
 a=1-g/rg;b=c*(1-y/rg);phi=r-g-y
 D=1.01*b+q*a*a
 hard=phi-D*(1e-4/q-l)-a*(1e-4-s)>=0
 h=np.where(hard,s-1e-4,s-q*l)
 den=D+np.where(hard,0,q*a)
 R=(phi+a*h)/den
 ap=y*y/rg**3;bp=-c*y*g/rg**3
 dp=1.01*bp+q*(2*a+(~hard))*ap
 grad=(a+ap*h-dp*R)/den
 return w*(l+R),w*a/den,w*grad,hard
def data():
 z=np.load('tracked.npz');rows=[]
 for name in z.files:
  k,j=map(int,name[1:].split('_'))
  a=pd.DataFrame(z[name],columns='k1 k2 v p l q w K F proj eta radius gap'.split())
  a['frame']=k;a['j']=j
  rows.append(a)
 x=pd.concat(rows,ignore_index=True)
 assert not x.duplicated(['k1','k2','frame','j']).any() and x.eta.max()==0
 p,l,q,w=x[['p','l','q','w']].values.T
 x['calcF'],x['calcK'],x['der'],x['hard']=law(p,l,q,w)
 eps=1e-10
 x['fd']=(law(p+eps,l,q,w)[0]-law(p-eps,l,q,w)[0])/(2*eps)
 x['k0']=law(p,0*l,q,w)[1]
 x['act']=x.K>1e-4
 x['project']=x.K*x.proj/217800
 x['kEq']=1/q
 x['effective']=(p-np.minimum(q*l,1e-4))*1e6
 return x
def paired(x,start=5,end=15):
 keys=['frame','k1','k2','v']
 sub=x[(x.j>=start)&(x.j<=end)]
 y=sub[sub.j==start].merge(sub[sub.j==end],on=keys,suffixes=['A','B'],how='outer')
 ac=sub[sub.act].groupby(keys).size().rename('nact').reset_index()
 y=y.merge(ac,on=keys,how='left')
 y['persistent']=y.nact==(end-start+1)
 y['common']=(y.KA>1e-4)&(y.KB>1e-4)
 return y
if __name__=='__main__':
 x=data()
 a=x[x.act]
 print('raw checks',x.shape,(x.p-(x.radius-x.gap)).abs().quantile([.5,.99,1]),'weights',a.w.quantile([0,.5,1]))
 for i,k in [('K','calcK'),('F','calcF'),('der','fd')]:
  print(i,np.linalg.norm(x[i]-x[k])/np.linalg.norm(x[i]))
 y=paired(x)
 for name,b in [('common',y[y.common]),('contin',y[y.persistent]),('contin reduce',y[y.persistent&(y.pB<y.pA)]),('contin positive',y[y.persistent&(y.pB<y.pA)&(y.pB>0)])]:
  print(name,len(b),b.frame.nunique())
  for col in ['p','l','K','der','kEq','w','F','k0','effective','hard']:
   u,v=[b[col+i].to_numpy(float) for i in ['A','B']]
   print(col,'%.6g %.6g grows %.2f'%(np.median(u),np.median(v),np.mean(v>u)))
 print('total difference', (y.projectB.sum()-y.projectA.sum())/16)
 for cat,t in [('new',y[~y.common]),('continued',y[y.common]),('persistent',y[y.persistent])]:
  print(cat,t.projectA.sum()/16,t.projectB.sum()/16)
