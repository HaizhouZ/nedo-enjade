from decomp import *
import torch.nn.functional as F
def inputs(obs):
 x=obs.transpose(-1,-2).reshape(-1,9)
 return 10*t.tanh(.1*t.cat([-x[:,:6],x[:,6:]],1))
def unit(z):
 return z*t.rsqrt(z.square().sum(-1,keepdim=True)/96+1e-5)
def center(z):return z-z.mean(-1,keepdim=True)
def pad(z):return F.pad(z,(0,1),value=1.)
def mm(z,u):return t.addmm(u[-1],z,u[:-1])
def reg(z,y,lam=1.e-9):
 x=pad(z).double()
 a=x.T@x
 a.diagonal().add_(lam*len(x))
 return t.linalg.solve(a,x.T@y.double()).float()
def basis(z,r):
 f=z.double()
 return t.linalg.eigh(f.T@f)[1][:,-r:].float()
def keep(A,num):
 # Pivoted Cholesky on the empirical feature covariance.
 z=A.double()
 z-=z.mean(0)
 C=z.T@z
 ids=[]
 for j in range(num):
  k=C.diagonal().argmax()
  ids.append(k)
  b=C.index_select(0,k[None])[0]
  C-=t.outer(b,b)/C.diagonal().max().clamp_min(1e-25)
 return t.stack(ids)
class Reduced(nn.Module):
 def __init__(self,wt):
  super().__init__()
  for k,v in wt.items():self.register_buffer(k,v)
 def project(self,obs,G):
  B,N=obs.shape[:2]
  e=mm(F.silu(mm(inputs(obs),self.inp)),self.enc)
  y=e+G.neighbor_mean(mm(unit(e),self.msg))
  h=F.gelu(mm(unit(y),self.mix))
  v=unit(mm(t.cat([y,h],1),self.out))
  return v
 def forward(self,obs,G):
  B,N=obs.shape[:2]
  v=self.project(obs,G)
  z=F.silu(mm(v,self.tip))
  d=mm(t.cat([v,z],1),self.head).tanh().reshape(B,N,3)
  avg=v.view(B,N,-1).mean(1)
  u=mm(F.silu(mm(avg,self.sa)),self.sb)
  return d,(2*t.tanh(.5*u)-1)[:,None]
@t.no_grad()
def reduce(src,variants):
 t.set_num_threads(2)
 t.backends.cuda.matmul.allow_tf32=False
 net=teacher(src)
 block=net.blocks[0];G=graph(here/src,15)
 xx,targets,gs=data(here/src,list(range(605,1201,20))+(list(range(10,601,20)) if os.getenv('MORE') else []))
 def batch(obs):
  x=inputs(obs)
  pre=net.input_encoder[0](x)
  h=net.input_encoder[2](F.silu(pre))
  m=block.projection(block.norm1(h))
  a=h+G.neighbor_mean(m)
  b=block.mlp[0](block.norm2(a))
  v=a+block.mlp[2](F.gelu(b))
  normed=net.output_norm(v)
  d=net.direction_head[0](normed)
  logit=net.direction_head[2](F.silu(d))
  return x,pre,center(h),center(m),center(a),b,center(v),d,logit,normed.reshape(15,-1,96).mean(1)
 P=[]
 for i in range(0,len(xx),15):
  rec=batch(xx[i:i+15])
  P.append([v[::37].clone() if k!=9 else v for k,v in enumerate(rec)])
 X,E,H,M,A,B,V,D,L,means=[t.cat(v) for v in zip(*P)]
 A1=keep(F.silu(E),96);B1=keep(F.gelu(B),384);D1=keep(F.silu(D),96)
 s0=net.scale_head[0](means)
 s1=net.scale_head[2](F.silu(s0))
 vs,ys,ms=data(here/src,range(615,1201,20))
 for k in variants:
  n,r,h,v,nd=map(int,k.split('-'))
  U=basis(t.cat([H,M]),r)
  W=basis(V,v)
  m=Reduced(dict(inp=reg(X,E[:,A1[:n]]),enc=reg(F.silu(E[:,A1[:n]]),H@U),msg=reg(unit(H@U),M@U),
     mix=reg(unit(A@U),B[:,B1[:h]]),out=reg(t.cat([A@U,F.gelu(B[:,B1[:h]])],1),V@W),
     tip=reg(unit(V@W),D[:,D1[:nd]]),head=reg(t.cat([unit(V@W),F.silu(D[:,D1[:nd]])],1),L)))
  # The pooled scale predictor is fit on outputs of the reduced operator.
  summary=t.cat([m.project(x,G).reshape(15,-1,v).mean(1) for x in xx.split(15)])
  m.register_buffer('sa',reg(summary,s0,1e-5))
  m.register_buffer('sb',reg(F.silu(mm(summary,m.sa)),s1,1e-5))
  er=[]
  for x,y,target in zip(vs.split(15),ys.split(15),ms.split(15)):
   pred,inc=m(x,G)
   er.append(t.stack([(rms(pred*(inc-target).exp()-y)/rms(y)).flatten(),rms(inc-target).flatten()]))
  err=t.stack(er)
  name=('x' if os.getenv('MORE') else 'p')+k
  print(src,name,sum(u.numel() for u in m.buffers()),float(1-err[:,0].square().mean()),float(err[:,1].mean()),err[:,0].mean(0).cpu().numpy().round(3))
  t.save(m.state_dict(),here/src/(name+'.pt'))
if __name__=='__main__':reduce(sys.argv[1],sys.argv[2:])
