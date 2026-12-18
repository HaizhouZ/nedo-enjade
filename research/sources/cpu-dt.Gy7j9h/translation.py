"""StVK plane stress in 3D, maintained biaxial tension, manufactured exact equilibrium."""
from sweep import *
from nedo.state import History
from scipy.sparse.linalg import cg
torch.set_num_interop_threads(1)
class Inference(torch.nn.Module):
 def __init__(self):
  super().__init__();self.model=net
 def forward(self,g,previous,dx,ctx,diag,neighbors,rows):
  return self.model(gradient=g,history=History(previous,dx,None),pinned=torch.zeros_like(g[0,:,0],dtype=torch.bool),
      graph=MeshGraph(neighbors,rows),node_context=ctx,local_curvature=diag)[0]
@torch.inference_mode()
def compile_cpu():
 g=torch.randn(1,32,3);args=(g,g,g,g[:,:,:1],g.abs()+1,torch.arange(32),torch.arange(33))
 m=Inference().eval()
 mod=torch.jit.freeze(torch.jit.trace(m,args,check_trace=False))
 torch.testing.assert_close(mod(*args),m(*args))
 return mod
class Membrane:
 def __init__(self,i):
  xyz,self.t,self.grad,self.area,self.C,self.ids,self.mass,self.graph,self.e=setup(i,True)
  self.target=xyz*1.15
  self.idx=self.ids.ravel()
  self.flat=((self.ids[:,:,None]*self.e.size)+self.ids[:,None,:]).ravel()
  uniq,self.scatter=np.unique(self.flat,return_inverse=True)
  self.scatter=self.scatter.ravel()
  self.col=(uniq%self.e.size).astype(np.int32)
  self.ptr=np.r_[0,np.bincount(uniq//self.e.size).cumsum()].astype(np.int32)
  self.load,self.K=self.assemble(np.zeros_like(self.e))
  inv=sp.diags(self.mass**-.5)
  self.lam=eigsh(inv@self.K@inv,k=1,which='LA',tol=1e-6,return_eigenvectors=False,v0=np.random.default_rng(i).normal(size=len(self.e)))[0]
  g,A=self.assemble(self.e)
  d=np.random.default_rng(123).normal(size=len(g));d/=np.linalg.norm(d)
  fd=(self.assemble(self.e+1e-6*d)[0]-self.assemble(self.e-1e-6*d)[0])/2e-6
  self.diff=np.linalg.norm(fd-A@d)/np.linalg.norm(fd)
  assert self.diff<1e-6
 def assemble(self,e):
  F=(self.target+e.reshape(-1,3))[self.t].transpose(0,2,1)@self.grad
  strain=F.transpose(0,2,1)@F-np.eye(2)
  stress=np.stack([strain[:,0,0]/2,strain[:,1,1]/2,strain[:,0,1]],1)@self.C
  x,y=F.transpose(2,0,1)
  a,b=self.grad.transpose(2,0,1)
  B=np.stack([a[:,:,None]*x[:,None],b[:,:,None]*y[:,None],a[:,:,None]*y[:,None]+b[:,:,None]*x[:,None]],1).reshape(-1,3,9)
  force=np.bincount(self.idx,(np.einsum('fi,fij->fj',stress,B)*self.area[:,None]).ravel())
  S=stress[:,[0,2,2,1]].reshape(-1,2,2)
  h=B.transpose(0,2,1)@self.C@B
  geo=self.grad@S@self.grad.transpose(0,2,1)
  for j in range(3):h[:,j::3,j::3]+=geo
  vals=np.bincount(self.scatter,(h*self.area[:,None,None]).ravel())
  return force,sp.csr_matrix((vals,self.col,self.ptr),shape=(len(e),len(e)))
@torch.inference_mode()
def run_case(i,obj,hz,ctx,method,stiff=1.):
 e=obj.e.copy();mass=obj.mass*hz**2
 tensor=lambda x:torch.from_numpy(x.reshape(1,-1,3)).float()
 last=torch.zeros_like(tensor(e));prev=last.clone()
 context=torch.full_like(last[:,:,:1],math.log2(120/ctx)/2)
 graph=obj.graph
 out=dict(frame=i,hz=hz,context=ctx,stiffness_multiplier=stiff,method=method,kappa=1+stiff*obj.lam/hz**2,mm0=mm(e),tangent_check=obj.diff)
 for k in range(1,51):
  if mm(e)>1e-9:
   f,H=obj.assemble(e)
   g=(f-obj.load)*stiff+mass*e
   A=H*stiff+sp.diags(mass)
   D=A.diagonal()
   if method=='pcg':
    dx,info=cg(A,-g,M=sp.diags(1/D),maxiter=100,rtol=1e-9,atol=1e-15)
    assert info>=0
    e+=dx
   else:
    gt=tensor(g)
    direction=infer(gt,prev,last,context,tensor(D),graph.neighbors,graph.row_ptr)
    if k==1:
     ref=Inference()(gt,prev,last,context,tensor(D),graph.neighbors,graph.row_ptr)
     torch.testing.assert_close(direction,ref,atol=1e-5,rtol=1e-4)
    u,v,second=projected_basis(direction,last)
    mul=lambda q:tensor(A@q.numpy().ravel())
    last=projected_step(u,v,second,gt,mul(u),mul(v))
    prev=gt
    # Free membrane has zero resultant internal force. Solve the three
    # translation coordinates from the current residual and predicted step.
    if k>=21:
     m=mass.reshape(-1,3)
     shift=(g.reshape(-1,3)+m*last.numpy()[0]).sum(0)/m.sum(0)
     last=last-torch.tensor(shift,dtype=torch.float32)
    e+=last.numpy().ravel()
  out[f'mm{k}']=mm(e)
  if k in (10,20,50):
   ex=e.reshape(-1,3)
   out[f'trans{k}']=float(np.linalg.norm(ex.mean(0))*1000)
   out[f'shape{k}']=mm(ex-ex.mean(0))
  assert np.isfinite(e).all()
 return out
def process(i):
 obj=Membrane(i)
 rows=[]
 for hz in (30,60,300):
  for method,ctx,stiff in dict.fromkeys([('net',hz,1.)]):
   rows.append(run_case(i,obj,hz,ctx,method,stiff))
 assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
 print('done',i,obj.diff,flush=True)
 return rows
if __name__=='__main__':
 import multiprocessing as mp
 infer=compile_cpu()
 with mp.get_context('fork').Pool(4) as pool,open(root/'translation.csv','w') as f:
  w=None
  for rows in pool.imap_unordered(process,[0,1,4,16,17,19,20,21,26,45]):
   if w is None:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
   w.writerows(rows);f.flush()
