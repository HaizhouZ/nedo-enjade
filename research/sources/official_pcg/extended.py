from scene_test import *
import warp as wp
from nedo.energy.kernels import _resolve_cloth_pair
from nedo.warp_utils import from_torch,warp_stream
import sys,time
@wp.kernel(enable_backward=False)
def active(x:wp.array[wp.vec3],faces:wp.array2d[wp.int32],edges:wp.array2d[wp.int32],v:wp.array[wp.int32],f:wp.array[wp.int32],a:wp.array[wp.int32],b:wp.array[wp.int32],rad:float,eps:float,ids:wp.array2d[wp.int32],weight:wp.array2d[float],sep:wp.array[wp.vec3],count:wp.array[wp.int32]):
 i=wp.tid()
 hit,r,idx,wt=_resolve_cloth_pair(i,v.shape[0],x,faces,edges,v,f,a,b,rad,eps)
 if hit and wp.length(r)<rad and wp.length(r)>0.0:
  j=wp.atomic_add(count,0,1)
  if j<ids.shape[0]:
   for l in range(4):
    ids[j,l]=idx[l]
    weight[j,l]=wt[l]
   sep[j]=r
P=c.physics;M=c.material;I=torch.eye(3,device=device)
def dot(a,b):return (a*b).sum(-1,keepdim=True)
def norm(a):return torch.linalg.vector_norm(a,dim=-1,keepdim=True)
def outer(a,b):return a[...,None]*b[...,None,:]
def cross(a,b):return torch.linalg.cross(a,b)
def skew(a):
 x,y,z=a.unbind(-1);o=x*0
 return torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).view(-1,3,3)
F=m.faces.long();B=m.bending_indices.long();L=len(m.rest)
dm=m.dm_inverse
D=torch.cat((-dm.sum(1,keepdim=True),dm),1)
D0=(D[:,:,0,None,None]*I).reshape(-1,9,3).transpose(1,2)
D1=(D[:,:,1,None,None]*I).reshape(-1,9,3).transpose(1,2)
T=lambda x:x.transpose(-1,-2)
Kmu=M.tri_ke*(T(D0)@D0+T(D1)@D1)
bulk=M.tri_ke+M.tri_ka
def stretch(x):
 y=x[F];f=T(y[:,1:]-y[:,:1])@dm;u,v=f.unbind(-1)
 z=cross(u,v);J=norm(z).clamp_min(1e-10);n=z/J
 C=skew(u)@D1-skew(v)@D0
 d=(n[:,None]@C).squeeze(1)
 Q=T(D1)@skew(n)@D0
 # Separate normal and tangent subspaces. Cap the two destabilizing terms
 # by mu so the membrane blocks are PSD before adding inertia.
 a,b=dot(u,u),dot(v,v)
 lmax=.5*(a+b+((a-b).square()+4*dot(u,v).square()).sqrt())
 coeff=bulk*(J-1)-M.tri_ke
 H=(T(C)@C-outer(d,d))*torch.maximum(coeff/J,-M.tri_ke/lmax.clamp_min(1.e-12))[:,:,None]+(Q+T(Q))*coeff.clamp(-M.tri_ke,M.tri_ke)[:,:,None]
 return m.face_area[:,None,None]*(Kmu+bulk*outer(d,d)+H)
def bend(x):
 i,j,k,l=x[B].unbind(1);a,b,h,d=k-i,l-i,l-j,k-j
 n=cross(a,b);q=cross(h,d);e=l-k
 al,bl,el=map(norm,(n,q,e));t=e/el.clamp_min(1e-6)
 n=n/al.clamp_min(1e-6);q=q/bl.clamp_min(1e-6)
 g1=cross(n,t)/al.clamp_min(1e-6);g2=cross(t,q)/bl.clamp_min(1e-6)
 ga,gb,gc,gd=cross(b,g1),cross(g1,a),cross(d,g2),cross(g2,h)
 g=torch.cat((-ga-gb,-gc-gd,ga+gd,gb+gc),1)
 return outer(g,g)*(m.bending_weight[:,None,None]*((al>=1e-6)&(bl>=1e-6)&(el>=1e-6))[:,:,None])
def contact(n,gap,dx,rad,K,mu):
 dep=(rad-gap).clamp_min(0)
 t=dx-dot(dx,n)*n;r=norm(t);u=t/r.clamp_min(1e-20)
 eps=P.friction_eps*P.dt;rho=(r/eps).clamp_max(1)
 a=torch.where(r<eps,(2-rho)/eps,1/r.clamp_min(eps));b=2*(1-rho)/eps
 nn=outer(n,n)
 return (2*K/rad*dep)[...,None]*nn+(mu*K/rad*dep.square())[...,None]*(a[...,None]*(I-nn)+(b-a)[...,None]*outer(u,u))
cap=65536
ids=torch.empty((cap,4),device=device,dtype=torch.int32);weight=ids.float();sep=m.rest.new_empty(cap,3)
count=ids.new_zeros(1)
def system(s):
 x=s.candidate;y=s.body_contact;n=y.collision_normals
 A=contact(n,dot(x[:,None]-y.collision_points,n),(x-s.positions)[:,None]-y.collision_displacement,P.body_contact_radius,P.body_contact_stiffness,M.friction).sum(1)
 A+=I*(m.vertex_mass/P.dt**2)[:,None,None]
 p=s.collision_snapshot.contacts;count.zero_()
 wp.launch(active,len(p.vertex_ids)+len(p.edge_a),inputs=[from_torch(x,dtype=wp.vec3),w.energy.static[1],w.energy.static[-1],*w.energy._pair_arrays(p),P.cloth_contact_radius,c.solver.edge_eps,from_torch(ids),from_torch(weight),from_torch(sep,dtype=wp.vec3),from_torch(count)],stream=warp_stream(device))
 H=stretch(x);G=bend(x)
 nc=int(count.item());assert nc<=cap
 ix=ids[:nc].long();wt=weight[:nc];r=sep[:nc];d=norm(r)
 K=contact(r/d,d,((x-s.positions)[ix]*wt[:,:,None]).sum(1),P.cloth_contact_radius,P.cloth_contact_stiffness,M.cloth_friction if M.cloth_friction is not None else M.friction)
 C=(outer(wt,wt)[:,:,None,:,None]*K[:,None,:,None,:]).reshape(-1,12,12)
 return A,H,G,ix,C
def mul(A,x):return torch.bmm(A,x.unsqueeze(-1)).squeeze(-1)
class Krylov:
 def __init__(self,n):
  self.idx=torch.cat((B,torch.arange(n,device=device)[:,None].expand(-1,4)%L))
  self.K=m.rest.new_zeros(len(self.idx),12,12);self.H=m.rest.new_empty(len(F),9,9)
  self.A=m.rest.new_empty(L,3,3);self.inv=torch.empty_like(self.A)
  self.x,self.r,self.p=[torch.zeros_like(m.rest) for _ in range(3)]
  self.rz=m.rest.new_ones(());self.limit=self.rz.clone();self.graph=None
 def mv(self,p):
  out=mul(self.A,p)
  for idx,H in ((F,self.H),(self.idx,self.K)):
   q=mul(H,p.index_select(0,idx.view(-1)).view(len(idx),-1))
   out.index_add_(0,idx.view(-1),q.view(-1,3))
  return out
 def inner(self):
  ap=self.mv(self.p);den=(ap*self.p).sum()
  use=(self.rz>self.limit)&(den>0)
  a=torch.where(use,self.rz/den,0.)
  self.x.add_(a*self.p);self.r.sub_(a*ap)
  z=mul(self.inv,self.r);new=(z*self.r).sum()
  self.p.copy_(z+torch.where(use,new/self.rz,0.)*self.p)
  self.rz.copy_(torch.where(use,new,0.))
 def solve(self,sys,g):
  A,H,G,ix,C=sys;n=len(ix)
  self.A.copy_(A);self.H.copy_(H);self.K[:len(B)].copy_(G);self.K[len(B):].zero_()
  self.K[len(B):len(B)+n].copy_(C);self.idx[len(B):len(B)+n].copy_(ix)
  diag=A.clone()
  for idx,K in ((F,H),(B,G),(ix,C)):
   l=idx.shape[1]
   blocks=K.view(len(idx),l,3,l,3).diagonal(dim1=1,dim2=3).movedim(-1,1)
   diag.index_add_(0,idx.flatten(),blocks.reshape(-1,3,3))
  self.inv.copy_(torch.linalg.inv_ex(diag)[0])
  self.x.zero_();self.r.copy_(-g);self.p.copy_(mul(self.inv,self.r))
  self.rz.copy_((self.p*self.r).sum());self.limit.copy_(self.rz*1.e-12)
  if self.graph is None:
   for _ in range(10):self.inner()
   self.graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
    for _ in range(10):self.inner()
   repeat=9
  else:repeat=10
  for _ in range(repeat):self.graph.replay()
  return self.x
def run(k,solver):
 s=load(k);g=grad(s);a=[rms(g)];meta=[]
 for j in range(1000):
  sys=system(s)
  dx=solver.solve(sys,g)
  slope=(dx*g).sum()
  lin=norm((solver.mv(dx)+g).flatten())/norm(g.flatten())
  base=s.candidate;snap=s.collision_snapshot
  # Backtrack when the endpoint slope overshoots the initial slope in magnitude.
  start=max(0,int(np.ceil(np.log2(max(1.,float(norm(dx).max())/.002)))))
  for t in range(start,start+12):
   s.collision_snapshot=snap;s.candidate=base
   s.candidate=w._truncate(s,base+dx*(.5**t));g1=grad(s)
   if (g1*dx).sum()<=-.5*slope:break
  g=g1;a.append(rms(g))
  meta.append([len(sys[3]),t,float(lin),float(slope)])
  if j in [0,4,14,29,49,99,199,499,999]:print(k,j+1,a[-1],meta[-1],flush=True)
  assert np.isfinite(a[-1])
 (root/f'full-{k}.json').write_text(json.dumps(a))
 (root/f'quality-{k}.json').write_text(json.dumps(meta))
if __name__=='__main__':
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  solver=Krylov(cap)
  for k in (list(map(int,sys.argv[1:])) or frames):run(k,solver)
