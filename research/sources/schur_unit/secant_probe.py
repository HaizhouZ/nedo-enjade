from block_split import *
def contacts(p,n):
 q=p['packet'];ids=q[:,:4].contiguous().view(t.int32).long();wt=q[:,4:8].double()
 hi=t.where(wt!=0,ids,-1).amax(1)
 ball=(hi>=13005)&(hi<15567)&((ids>=0)&(ids<n)&(wt!=0)).any(1)
 K=q[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
 valid=(ids>=0)&(ids<n)
 def diag(use):
  z=valid&use[:,None]
  return t.zeros((n,3,3),dtype=t.double).index_add_(0,ids[z],(K[:,None]*wt.square()[...,None,None])[z]).numpy()
 def scatter(F):
  z=valid&ball[:,None]
  return t.zeros((n,3),dtype=t.double).index_add_(0,ids[z],(wt[:,:,None]*F[:,None])[z]).numpy()
 def action(s):
  u=(s[ids.clamp(0,n-1)]*(wt*valid)[:,:,None]).sum(1)
  return scatter((K@u[:,:,None]).squeeze(-1))
 N=unit(p['st'][:,4:7].double());force=q[:,8:11].double()
 return diag(ball),diag(~ball),scatter(force),action,scatter(force-N*dot(N,force)[:,None])
def test(arg):
 k,j=arg
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False)
 d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];n=len(d['diag']);post=a['post']
 s=a['dx'][0].double();v=s.numpy()
 y=(p['rhs'][0].double()-post['rhs'][0].double()).numpy()
 S,C,F,A,_=contacts(p,n);U,V,G,B,T=contacts(post,n)
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(d['row'],minlength=n).cumsum()]),shape=(n*3,n*3))
 hv=(H@v.ravel()).reshape(-1,3)+(d['diag']@v[:,:,None]).squeeze(-1)
 norm=np.linalg.norm
 out=dict(frame=k,outer=j)
 def stats(tag,u,r):
  u=u.ravel();r=r.ravel()
  out[tag+'_cos']=u@r/(norm(u)*norm(r)+1e-40)
  out[tag+'_rel']=norm(u-r)/(norm(r)+1e-40)
  out[tag+'_ratio']=norm(u)/(norm(r)+1e-40)
 ball=(norm(S,axis=(1,2))+norm(U,axis=(1,2)))>0
 free=(norm(C,axis=(1,2))+norm(V,axis=(1,2))==0)&~ball
 stats('ball',hv[ball],y[ball]);stats('free',hv[free],y[free])
 stats('rest',hv[~ball],y[~ball]);stats('K',U,S)
 stats('Spre',A(s),F-G);stats('Spost',B(s),F-G)
 stats('move',(post['trial'][:n].double()-p['trial'][:n].double()).numpy(),v)
 # Hold bulk fixed at pre, other contacts at post. Change sphere blocks only.
 bulk=d['diag'].astype(float)-S-C
 ix=norm(T,axis=1)>0
 def jac(Z):return np.linalg.solve((bulk+V+Z)[ix],T[ix,:,None]).squeeze(-1)
 fresh=jac(U);stale=jac(S)
 stats('stale',stale,fresh)
 stats('iso',jac(U.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)/3),fresh)
 out['stale_work']=(T[ix]*stale).sum()/(T[ix]*fresh).sum()
 out['nfree']=int(free.sum())
 row=norm(S,axis=(1,2));drift=norm(U-S,axis=(1,2))/np.maximum(row,1e-30)
 out['changed']=np.mean(drift[row>0]>.5)
 out['stable']=np.mean(drift[row>0]<.1)
 for tag,mask in [('steady',(row>0)&(drift<.1)),('jump',(row>0)&(drift>.5))]:
  stats(tag,hv[mask],y[mask])
 return out
if __name__=='__main__':
 with Pool(6) as pool,open('secant_probe.csv','w') as h:
  for i,z in enumerate(pool.imap(test,old)):
   if not i:wr=csv.DictWriter(h,fieldnames=z);wr.writeheader()
   wr.writerow(z)
 a=np.genfromtxt('secant_probe.csv',delimiter=',',names=True)
 for k in a.dtype.names:print(k,*[round(np.median(a[k][a['outer']==j]),4) for j in [1,5,15]])
