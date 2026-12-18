from block_split import base,sp,t,np,Pool,csv,unit
eps=.01/300
def dot(x,y):return (x*y).sum(-1)
def one(arg):
 k,j=arg
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
 d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];b=p['rhs'][0].double().numpy();n=len(b)
 assert np.array_equal(d['xyz'],p['trial'][:n].numpy()) and np.linalg.norm(d['rhs']-b)<1e-5*np.linalg.norm(b)
 q=p['packet'];ix=q[:,:4].contiguous().view(t.int32).numpy();w=q[:,4:8].double().numpy()
 hi=np.where(w!=0,ix,-1).max(1)
 m=(hi>=n)&(hi<n+2562)&((ix>=0)&(ix<n)&(w!=0)).any(1)
 ix,w=ix[m],w[m];assert np.all(w[ix<0]==0)
 ix=ix.clip(0);q=q[m].double().numpy();st=p['st'][m].double();data=p['data'][m].double().numpy()
 N=unit(st[:,4:7]).numpy()
 def tan(x):return x-dot(N,x)[:,None]*N
 def J(x):return (w[:,:,None]*x[ix]).sum(1)
 X=p['trial'].double().numpy()
 s=tan(J(X)-data[:,:3]);F=q[:,8:11];K=q[:,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
 assert np.allclose(data[:,12],.6)
 dual=dot(st[:,:3].numpy(),N).clip(0);fn=dot(F,N).clip(0)
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(d['row'],minlength=n).cumsum()]),shape=(n*3,n*3))
 D=d['diag'].astype(float)
 valid=ix<n
 out=[]
 for name,load in [('dual',dual),('force',fn)]:
  R=load*data[:,12]
  if R.sum()==0: continue
  for kind in ['local','spin']:
   v=np.zeros_like(X)
   if kind=='local':
    weight=w*dual[:,None]
    np.add.at(v,ix[valid],(-weight[:,:,None]*s[:,None])[valid])
    v/=np.bincount(ix[valid],weights=abs(weight[valid]),minlength=len(X)).clip(1e-25)[:,None]
   else:v[:n]=np.cross([0.,0.,1.],X[:n])
   u=tan(J(v));scale=-(dual@dot(s,u))/(dual@dot(u,u))
   v*=scale;u*=scale
   V=v[:n];A=V.ravel()@(H@V.ravel())+np.einsum('ni,nij,nj->',V,D,V)
   B=(b*V).sum();L=(tan(F)*u).sum();C=np.einsum('ni,nij,nj->',u,K,u)
   assert A>C>=0,(A,C)
   ss,su,uu=dot(s,s),dot(s,u),dot(u,u)
   def r(x):return np.sqrt((ss+2*x*su+x*x*uu).clip(0))
   def pot(x):
    z=r(x);return R@np.where(z<eps,z*z/eps*(1-z/(3*eps)),z-eps/3)
   def g(x):
    z=r(x);return R@((su+x*uu)*np.where(z<eps,(2-z/eps)/eps,1/z.clip(1e-30)))
   def solve(c,l):
    if g(0)>=l:return 0.
    lo,hi=0.,1.
    while g(hi)+c*hi<l:hi*=2
    for _ in range(48):
     mid=(lo+hi)/2
     if g(mid)+c*mid<l:lo=mid
     else:hi=mid
    return hi
   P=-g(0);h=1e-6
   assert np.isclose((pot(h)-pot(-h))/(2*h),-P,rtol=1e-5,atol=1e-11)
   out.append(dict(frame=k,outer=j,load=name,kind=kind,normal_sum=load.sum(),base_speed=300*R@r(0)/R.sum(),scale=scale,A=A,B=B,L=L,C=C,P=P,
     fb=max(0,L/C) if C else np.nan,pot=solve(0,0),full_fb=max(0,B/A),full_pot=solve(A-C,B-L),
     force_only=max(0,(B-L+P)/A),curve_only=solve(A-C,B-P),fraction=C/A))
 return out
if __name__=='__main__':
 t.set_num_threads(1)
 with Pool(6) as pool,open('friction_line.csv','w') as f:
  writer=None
  for rows in pool.imap(one,[(k,j) for k in range(605,1201,5) for j in [1,5,15]]):
   for row in rows:
    if writer is None:writer=csv.DictWriter(f,row.keys());writer.writeheader()
    writer.writerow(row)
