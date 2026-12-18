import os,sys,time,math
from pathlib import Path
import torch as t
from torch import nn
from stats import sample
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[6]/'official_fb'),str(Path.home()/'Documents/nedo-official')]
from triton_graph import SymmetricTritonGraph
def graph(data,b=1):
 ids,ptr=t.load(data/'edges.pt',weights_only=True,map_location='cuda')
 n=len(ptr)-1
 return SymmetricTritonGraph((ids[None]+n*t.arange(b,device='cuda')[:,None]).flatten(),t.cat([((ptr[1:])[None]+len(ids)*t.arange(b,device='cuda')[:,None]).flatten().new_zeros(1),(ptr[1:][None]+len(ids)*t.arange(b,device='cuda')[:,None]).flatten()]))
def rms(x):return x.square().mean((-2,-1),keepdim=True).clamp_min(1.e-30).sqrt()
def prepare(r,p,s,l):
 a=rms(r)
 return t.stack([r/a,p/a,s/l.exp()],-1)
class Filter(nn.Module):
 def __init__(self,n=12):
  super().__init__()
  self.u=nn.Parameter(t.randn(3,n)*t.tensor([.8,.5,3.])[:,None])
  self.f=nn.Parameter(t.randn(n,2*n)*.25)
  self.g=nn.Parameter(t.randn(n,2*n)*.25)
  self.w=nn.Parameter(t.randn(2*n)*.03)
  self.amp=nn.Parameter(t.randn(3*n,3)*.45)
  self.off=nn.Parameter(t.zeros(3))
  self.axis=nn.Parameter(t.ones(3,n))
  self.b=nn.Parameter(t.zeros(3,2*n))
  self.side=nn.Parameter(t.ones(3,2*n))
 def forward(self,obs,graph):
  B,N=obs.shape[:2]
  x=obs.reshape(-1,3)@self.u
  x=x.view(B,N,3,-1)*self.axis
  z=x*t.rsqrt(1.+x.square().mean(2,keepdim=True))
  p=graph.neighbor_mean(z.flatten(2).view(B*N,-1)).view_as(z)
  h=(z.flatten(0,2)@self.f+p.flatten(0,2)@self.g).view(B,N,3,-1)+self.b
  a=h*t.rsqrt(1.+h.square().mean(2,keepdim=True))
  feat=t.cat([z.square().mean((1,2)),a.square().mean((1,2))],-1)
  gain=2*t.tanh((feat@self.amp+self.off)*.5)-1
  v=((a*self.side)*self.w).sum(-1)
  return v.tanh(),gain[:,None]
def data(src,k):
 r,d,s,l,m,u=sample(src,k)
 prev=lambda y:t.cat([t.zeros_like(y[:,:1]),y[:,:-1]],1)
 z=prepare(r,prev(r),prev(s),l)
 return [a.flatten(0,1).contiguous() for a in [z,d/m.exp(),m-l]]
def fit(src,filename,steps=6000,n=12,cls=Filter):
 t.manual_seed(460)
 t.backends.cuda.matmul.allow_tf32=True
 t.set_num_threads(2)
 folder=here/src;B=3
 ds=data(folder,list(range(605,1201,20))+(list(range(2010,2601,20)) if os.getenv("REAL") else [])+(list(range(10,601,20)) if os.getenv('MORE') else []))
 val=data(folder,range(615,1201,20))
 G=graph(folder,B)
 model=cls(n).cuda()
 if os.getenv('RESUME'):
  model.load_state_dict(t.load(folder/(os.environ['RESUME']+'.pt'),weights_only=True))
 stage=os.getenv('STAGE')
 mult=float(os.environ.get('LR','.006'))
 opt=t.optim.AdamW(model.parameters(),lr=.007,weight_decay=.0001,fused=True,capturable=True)
 lr=t.tensor(mult*.1,device='cuda')
 opt.param_groups[0]['lr']=lr
 def err(batch):
  x,y,g=batch
  d,m=model(x,G)
  er=((d*(m-g).exp()-y).square().mean((1,2))/y.square().mean((1,2)))
  return er,(g-m).square().mean((1,2))
 def step():
  opt.zero_grad(set_to_none=True)
  idx=t.randint(0,len(ds[0]),(B,),device='cuda')
  if os.getenv('EARLY'):idx[0]=idx[0]//15*15+t.randint(0,4,(),device='cuda')
  if stage:
   lo,hi=map(int,stage.split(','))
   idx=idx//15*15+t.randint(lo,hi,(B,),device='cuda')
  a,b=err([q.index_select(0,idx) for q in ds])
  loss=(t.log1p(a)+2*b).mean()
  loss.backward()
  t.nn.utils.clip_grad_norm_(model.parameters(),2.)
  opt.step()
  return loss
 for _ in range(8):step()
 cg=t.cuda.CUDAGraph()
 with t.cuda.graph(cg):loss=step()
 start=time.time()
 for i in range(steps):
  if i%20==0:lr.fill_(mult*(.005+.975*math.cos(i/steps*math.pi/2)**2))
  cg.replay()
  if i+1 in [500,2000,4000,8000,16000,steps]:
   with t.no_grad():
    e=t.stack([t.stack(err([q[j:j+B] for q in val])) for j in range(0,len(val[0]),B)]).transpose(0,1).reshape(2,-1,15)
    print(src,filename,i+1,round(time.time()-start,2),float(loss),float(1-e[0].mean()),float(e[1].mean().sqrt()),e[0].mean(0).sqrt().cpu().numpy().round(3))
    t.save(model.state_dict(),folder/(filename+'.pt'))
if __name__=='__main__':
 s=t.cuda.Stream()
 with t.cuda.stream(s):fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
