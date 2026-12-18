from sweep import *
from feedback import observe,mask
from nedo.state import History
from diffnet import LearnedOptimizer as Model
from hyper import Membrane
import multiprocessing as mp
net=Model(context_channels=7,direction_only=True).eval()
net.load_state_dict(torch.load('../../cloud/f200/feedback/step-80.pt',map_location='cpu',weights_only=True)['network'])
class Inference(torch.nn.Module):
 def __init__(self):
  super().__init__();self.model=net
 def forward(self,g,prev,last,ctx,diag,nbr,ptr):
  return self.model(gradient=g,history=History(prev,last,None),pinned=torch.zeros_like(g[0,:,0],dtype=torch.bool),graph=MeshGraph(nbr,ptr),node_context=ctx,local_curvature=diag)[0]
@torch.inference_mode()
def run(i):
 obj=Membrane(i);out=[];graph=obj.graph
 for hz,ctx,scale,mode in [(30,30,1,'plain'),(300,300,1,'plain'),(30,300,1,'ctx300'),(30,30,.01,'matched'),(30,30,1,'odd'),(30,30,1,'center'),(30,30,1,'both'),(300,300,1,'odd')]:
  e=obj.e.copy();mass=obj.mass*hz**2;A=obj.K*scale+sp.diags(mass)
  tensor=lambda a:torch.from_numpy(a.reshape(1,-1,3)).float()
  diag=tensor(A.diagonal());prev=torch.zeros_like(diag);last=prev.clone()
  c=torch.zeros_like(prev[...,:1])+math.log2(120/ctx)/2;obs=torch.zeros(*c.shape[:2],6)
  m=mass.reshape(-1,3)
  for k in range(1,101):
   g=tensor(A@e);x=torch.cat((c,obs),-1);args=(x,diag,graph.neighbors,graph.row_ptr)
   d=infer(g,prev,last,*args)
   if mode in ('odd','both'):d=(d-infer(-g,-prev,-last,*args))*.5
   u,v,b=projected_basis(d,last)
   mul=lambda q:tensor(A@q.numpy().ravel())
   p=projected_step(u,v,b,g,mul(u),mul(v))
   last=p
   if mode in ('center','both'):
    last=p-torch.tensor(((A@e).reshape(-1,3)+m*p.numpy()[0]).sum(0)/m.sum(0),dtype=torch.float32)
   obs=observe(d,u,v,p,last,-g,diag,torch.tensor([True]),mask('step',d))
   prev=g;e+=last.numpy().ravel()
   if k in (1,10,20,50,100):
    xyz=e.reshape(-1,3);shift=xyz.mean(0)
    out.append([i,hz,mode,k,mm(e),np.linalg.norm(shift)*1000,mm(xyz-shift),np.sqrt(np.mean((A@e)**2)),1+scale*obj.lam/hz**2])
 return out
if __name__=='__main__':
 with torch.inference_mode():
  g=torch.randn(1,32,3);args=(g,g,g,torch.randn(1,32,7),g.abs()+1,torch.arange(32),torch.arange(33))
  infer=torch.jit.freeze(torch.jit.trace(Inference().eval(),args,check_trace=False))
  torch.testing.assert_close(infer(*args),Inference()(*args))
 with mp.get_context('fork').Pool(5) as pool,open('isolate.csv','w') as f:
  w=csv.writer(f);w.writerow('frame hz mode k mm translation shape force kappa'.split())
  for rows in pool.imap_unordered(run,[0,1,4,16,17,19,20,21,26,45]):
   w.writerows(rows);f.flush();print(rows[0][0],flush=True)
