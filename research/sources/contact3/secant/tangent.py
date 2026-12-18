import torch as t
cross=t.linalg.cross
def dot(a,b):return (a*b).sum(-1)
def norm(x):return x.norm(dim=-1).clamp_min(1e-24)
def unit(x):return x/norm(x)[:,None]
def action(a,p,s):
 X=p['trial'].double();n=len(s)
 out=a['mass'][:n].double().reshape(-1,1)*90000*s
 e=a['elements'].view(t.int32)
 tr,be=[r[(r[:,0]>=0)&(r[:,1]>=0)&(r[:,0]<n)] for r in e.split([a['tri'],len(e)-a['tri']])]
 i=tr[:,:3].long();f=tr.view(t.float32).double()
 r=f[:,7:11].reshape(-1,2,2);m=t.cat([-r.sum(1,keepdim=True),r],1)
 A,B=(m.transpose(1,2)@X[i]).unbind(1)
 U,V=(m.transpose(1,2)@s[i]).unbind(1)
 mu,lam,alpha,area=f[:,[11,14,15,16]].T
 J=norm(cross(A,B));N=unit(cross(A,B));stress=lam*(J-alpha)
 pos=(mu+stress).relu();neg=(mu-stress).relu()
 base=.5*(pos+neg);cc=.5*(pos-neg)
 g0,g1=cross(B,N),cross(N,A)
 q=lam*(dot(g0,U)+dot(g1,V))
 d=stress.relu()/J
 c0=base-mu-d*dot(B,B);c1=d*dot(A,B);c2=base-mu-d*dot(A,A)
 u,v=dot(N,U),dot(N,V)
 y0=q[:,None]*g0+base[:,None]*U-N*(c0*u+c1*v)[:,None]-cc[:,None]*cross(N,V)
 y1=q[:,None]*g1+base[:,None]*V-N*(c1*u+c2*v)[:,None]+cc[:,None]*cross(N,U)
 out.index_add_(0,i.flatten(),(area[:,None,None]*(m@t.stack([y0,y1],1))).flatten(0,1))
 i=be[:,:4].long();f=be.view(t.float32).double()
 x,y,z,w=X[i].unbind(1);edge=w-z;axis=unit(edge);aa,b,c,d=z-x,w-x,w-y,z-y
 r,h=cross(aa,b),cross(c,d)
 P,Q=unit(r)/norm(r)[:,None],unit(h)/norm(h)[:,None]
 g=t.stack([-norm(edge)[:,None]*P,-norm(edge)[:,None]*Q,dot(axis,b)[:,None]*P+dot(axis,c)[:,None]*Q,-dot(axis,aa)[:,None]*P-dot(axis,d)[:,None]*Q],1)
 out.index_add_(0,i.flatten(),(g*(f[:,7]*f[:,11]*(g*s[i]).sum((1,2)))[:,None,None]).flatten(0,1))
 q=p['packet'];ids=q[:,:4].contiguous().view(t.int32).long();w=q[:,4:8].double()
 valid=(ids>=0)&(ids<n)&(w!=0)
 K=q[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
 ds=(s[ids.clamp(0,n-1)]*(w*valid)[:,:,None]).sum(1)
 z=(K@ds[:,:,None]).squeeze(-1)
 out.index_add_(0,ids[valid],(w[:,:,None]*z[:,None])[valid])
 return out.numpy()
