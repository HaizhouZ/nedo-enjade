from pathlib import Path
import os
which=os.environ['PHYS']
src=(Path(__file__).resolve().parent.parent/(which+'.py')).read_text()
src=src[:src.index(' with open(dest/')] + """
 from enjade.common.fields import Field
 I=view(o.integration.integers)[0]
 assert I[Field.contact_area_enabled].item()==0 and abs(I[Field.fb_inverse].view(torch.float32).item()-.01)<1e-6 and abs(I[Field.mesh_width].view(torch.float32).item()-1e-4)<1e-9
 assert I[Field.contact_normal_form].item()==-2
 pack=view(o.assembly.contact_inputs)[0]
 def modify(limit,tol,only_k):
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  P=pack[rows];st=view(h.state)[0,rows];N=st[:,4:7].double()
  D=view(h.data)[0].T[rows];ids=P[:,:4].contiguous().view(torch.int32).long();wt=P[:,4:8]
  x=(trial[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
  p=D[:,15]-(x*N.float()).sum(1)
  L=(st[:,:3].double()*N).sum(1).clamp_min(0.)
  c=view(o.contact.compliance).reshape(-1)[rows].double()
  v=c*L;g=v*.01-p;rho=.01*c
  m=(L>1.e-6)&(L<limit)&(v<.004)&(g.abs()<=v*tol)&(st[:,7]==1)&(D[:,13]==0)&(c>0)
  if not m.any():return 0,0.
  r=rows[m];P=P[m].double();N=N[m];N=N/N.norm(dim=1,keepdim=True)
  H=P[:,11:17][:,[0,1,2,1,3,4,2,4,5]].view(-1,3,3)
  K=((H@N[...,None]).squeeze(-1)*N).sum(1)
  L=L[m];c=c[m];v=v[m];g=g[m];rho=rho[m]
  length=torch.hypot(g,v);a=1-g/length;b=c*(1-v/length)
  den=1.01*b+rho*(a*a+a)
  phi=length-g-v
  # Require both original and replacement to be inside compliant branch.
  # Blend towards the Jacobian at g=0, preserving the original FB residual.
  def ease(t):
   u=(2.-2.*t).clamp(0,1)
   return u.square()*(3-2*u)
  w=ease(g.abs()/(tol*v))*ease(L/limit)
  aa=a+w*(1-a);bb=b*(1-w)
  den2=1.01*bb+rho*(aa*aa+aa)
  pred=(P[:,8:11]*N).sum(1)
  new=L+phi/den2
  keep=(L+phi/den<1.e-4/rho)&(new<1.e-4/rho)&(new>0)&(pred>0)
  newK=torch.where(keep,aa/den2,K)
  delta=newK-K
  outer=N[:,[0,0,0,1,1,2]]*N[:,[0,1,2,1,2,2]]
  if only_k or which=='old':
   pack[r,11:17]=(P[:,11:17]+outer*delta[:,None]).float()
   if not only_k:
    pack[r,8:11]=(P[:,8:11]+N*torch.where(keep,new-pred,0.)[:,None]).float()
  else:
   scale=torch.where(keep,new/pred,1.)
   pack[r,8:11]=(P[:,8:11]*scale[:,None]).float()
   pack[r,11:17]=(P[:,11:17]*scale[:,None]+outer*(newK-scale*K)[:,None]).float()
  if not only_k:state.backend.force[o]()
  return int(keep.sum()),float((delta.abs()/K.clamp_min(.01)).mean())
 with open(dest/('smooth_'+which+'.csv'),'w',buffering=1) as file:
  wr=csv.writer(file);wr.writerow('mode frame j changed dK R rhs check'.split())
  for mode,limit,tol,only in [('raw',0,0,False),('light',.002,.2,False),('wide',.01,.4,False),('konly',.002,.2,True),('repeat',0,0,False)]:
   for i,k in enumerate(range(605,int(os.environ.get('END','1200')),10)):
    reset(k)
    np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
    for j in range(1,16):
     count,dk=modify(limit,tol,only) if limit else (0,0.)
     graph.replay()
     if j in (1,5,10,15):
      z=stats(k,j)
      assert np.isfinite(z).all() and z[8]<2e-6+z[2]*1e-6,(mode,k,j,z)
      wr.writerow([mode,k,j,count,dk,1000*z[5],1000*z[2],1000*z[8]])
   print(which,mode,'done',flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
