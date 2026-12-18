from measure import *
from check import Replay
from tangent import action
def pre_forces(a,post_idx):
 p=a['pre'];q=p['packet'];st=p['st'].double();data=p['data'].double()
 i=q[:,:4].contiguous().view(t.int32).long().clamp_min(0)
 w=q[:,4:8].double()
 X=p['trial'].double();x=(X[i]*w[:,:,None]).sum(1);slip=x-data[:,:3]
 N=st[:,4:7];axis=t.eye(3,dtype=t.double)[N.abs().argmin(1)]
 u=unit(t.linalg.cross(N,axis));v=t.linalg.cross(N,u)
 mu,eta,radius=data[:,[12,13,15]].T
 replay=Replay.__new__(Replay)
 replay.a=a;replay.n=a['dx'].shape[1];replay.mass=a['mass'].double()*300**2
 e=a['elements'].view(t.int32)
 replay.tr,replay.be=[k[(k[:,0]>=0)&(k[:,1]>=0)&(k[:,0]<replay.n)] for k in e.split([a['tri'],len(e)-a['tri']])]
 bulk=replay.shell(X)[1]
 inv=t.where(bulk>0,1/bulk.clamp_min(1e-30),0.)
 diag=(inv[i]*w.square()[:,:,None]).sum(1)
 c,cx,cy=[dot(diag,j.square()) for j in (N,u,v)]
 def evalf(L,T):
  fn,fu,fv,*_=response(dot(N,x)-radius,dot(u,slip),dot(v,slip),L,dot(T,u),dot(T,v),c,cx,cy,a['inv'].double(),a['width'].double(),mu,eta,dot(N,slip))
  return (N*fn[:,None]+u*fu[:,None]+v*fv[:,None])*st[:,7,None]
 src=a['post']['st'][post_idx].double();ns=src[:,4:7];z=src[:,:3]
 L=dot(z,ns).relu()
 T=z-L[:,None]*ns
 T=T-dot(T,N)[:,None]*N
 T=T*(mu*L/T.norm(dim=1).clamp_min(1e-25)).clamp_max(1.)[:,None]
 return evalf(dot(st[:,:3],N).relu(),st[:,:3]),evalf(L,T)
def case(arg):
 k,j=arg;z=dict(frame=k,outer=j)
 a=t.load(base/f'frame{k}-{j}.pt',map_location='cpu',weights_only=False);d=np.load(base/f'fb_{k:04d}_{j:02d}.npz')
 p=a['pre'];r=a['post'];n=len(d['diag']);s=r['trial'][:n].double()-p['trial'][:n].double();v=s.numpy()
 y=(p['rhs'][0].double()-r['rhs'][0].double()).numpy()
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(d['row'],minlength=n).cumsum()]),shape=(n*3,n*3))
 hv=(H@v.ravel()).reshape(-1,3)+(d['diag']@v[:,:,None]).squeeze(-1)
 m0,f0,fh,sc0,mask0=contact(p,n,s);m1,f1,fh1,sc1,mask1=contact(r,n,s)
 ball=m0|m1
 z['hcheck']=norm(action(a,p,s)-hv)/norm(hv)
 posthv=action(a,r,s)
 act1,old,_,match1=freeze(a)
 lookup=t.full((65536,),-1,dtype=t.long);lookup[r['slots'].long()]=t.arange(len(r['slots']))
 idx=lookup[p['slots'].long()]
 match0=(idx>=0)&match1[idx]
 assert match0.sum()==match1.sum() and (p['keys'][match0]==r['keys'][idx[match0]]).all()
 assert (p['st'][match0]==p['prior_st'][idx[match0]]).all()
 act0,new=pre_forces(a,idx)
 for key,act,q,mask in [('pre',act0,p,mask0),('post',act1,r,mask1)]:
  ref=q['packet'][:,8:11].double()
  z[key+'err']=float((act-ref).norm()/ref.norm())
  z[key+'ballerr']=float((act-ref)[mask].norm()/ref[mask].norm())
 z['matches']=int(match0.sum())
 for sphere in (False,True):
  d0=sc0(new-act0,match0&mask0 if sphere else match0)
  d1=sc1(old-act1,match1&mask1 if sphere else match1)
  for tag,m,yy,hh in ([('contact',slice(None),f0-f1,fh)] if sphere else [('all',slice(None),y,hv),('ball',ball,y,hv)]):
   for label,vec in [('raw',yy),('old',yy-d1),('new',yy+d0)]:
    compare(z,tag+label,vec[m],hh[m],v[m])
    h2=fh1 if sphere else posthv
    compare(z,tag+label+'post',vec[m],h2[m],v[m])
    z[tag+label+'postabs']=norm(vec[m]-h2[m])/norm(h2[m])
    z[tag+label+'abs']=norm(vec[m]-hh[m])/norm(hh[m])
 return z
if __name__=='__main__':
 t.set_num_threads(1)
 jobs=[(k,j) for k in range(605,1201,5) for j in (1,5,15)]
 if len(sys.argv)>1:
  for arg in jobs[::73]:print(arg,{k:round(float(v),5) for k,v in case(arg).items() if 'cos' in k or 'err' in k})
  quit()
 with Pool(6) as pool,open(out/'paired.csv','w',buffering=1) as fp:
  for i,z in enumerate(pool.imap(case,jobs)):
   if not i:wr=csv.DictWriter(fp,z.keys());wr.writeheader()
   wr.writerow(z)
