import numpy as np,torch,sys,time
from pathlib import Path
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_num_threads(3)
dev='cuda'
edges=torch.as_tensor(np.load('edges.npy'),device=dev)
I,J=torch.cat([edges,edges.flip(0)],1)
N=13005
d=torch.bincount(I,minlength=N)
idx=I.argsort()
adj=torch.sparse_csr_tensor(torch.cat([I.new_zeros(1),d.cumsum(0)]),J[idx],d[I[idx]].float().reciprocal(),size=(N,N),device=dev)
def mean(x):
 a=x.reshape(-1,N,3).transpose(0,1).reshape(N,-1)
 return (adj@a).reshape(N,-1,3).transpose(0,1).reshape(x.shape)
def dot(x,y):return (x*y).sum(-1,keepdims=True)
def norm(x):return x.square().mean(-1,keepdims=True).clamp_min(1e-35).sqrt()
def lag(x,l=1):return x if l==0 else torch.cat([torch.zeros_like(x[:l]),x[:-l]],0)
def feature(data):
 r,d,j,actual=data.flatten(2).unbind(1)
 s=lag(d);pr=lag(r);y=pr-r
 g=norm(r)
 f={'target':d,'r':r,'s':s,'pr':pr,'j':j,'pj':lag(j),'Nr':mean(r),'Ns':mean(s),'Npr':mean(pr),'Nj':mean(j),'sign':r.sign()}
 sy=dot(s,y)
 rr=dot(r,r)
 good=sy>1e-7*dot(s,s).sqrt()*dot(y,y).sqrt()
 def sec(a,b):return torch.where(good,a/b.clamp_min(1.e-30),torch.zeros_like(a))
 f['bb1']=r*sec(dot(s,s),sy)
 f['bb2']=r*sec(sy,dot(y,y))
 for hist in [1,5]:
  b=r
  rec=[]
  for t in range(hist):
   u,v=lag(s,t),lag(y,t)
   uv=dot(u,v)
   z=torch.where(lag(good,t),1/uv.clamp_min(1.e-30),torch.zeros_like(uv))
   alpha=z*dot(u,b)
   b=b-alpha*v
   rec.append((u,v,z,alpha))
  b=b*torch.where(good,sec(sy,dot(y,y)),torch.full_like(sy,1.e-3))
  for u,v,z,alpha in reversed(rec):
   b=b+u*(alpha-z*dot(v,b))
  f['lb'+str(hist)]=b
 # Type II Anderson, depth one: d = -gamma*s + alpha*(r+gamma*y)
 gamma=-dot(r,y)/dot(y,y).clamp_min(1e-30);gamma[0]=0
 f['aaS']=-gamma*s;f['aaR']=r+gamma*y
 # classical Polak-Ribiere+, standard Adam and RMSprop, along the observed force sequence
 beta=(-dot(r,y)/dot(pr,pr).clamp_min(1e-30)).clamp_min(0);beta[0]=0
 cg=[];m=0;v=0;v2=0;adam=[];prop=[]
 for k,(a,b) in enumerate(zip(r,beta)):
  cg.append(a if k==0 else a+b*cg[-1])
  m=.9*m+.1*a;v=.999*v+.001*a*a;v2=.9*v2+.1*a*a
  adam.append((m/(1-.9**(k+1)))/((v/(1-.999**(k+1))).sqrt()+1e-8))
  prop.append(a/(v2.sqrt()+1e-8))
 f['prcg']=torch.stack(cg);f['adam']=torch.stack(adam);f['prop']=torch.stack(prop)
 for h in [.25,.5,1,2,4,10]:
  t=h*g
  x=t*torch.tanh(r/t)
  f['cl'+str(h)]=x
  if h in (1,2,10):
   f['pcl'+str(h)]=t*torch.tanh(pr/t)
   f['Ncl'+str(h)]=mean(x)
   f['Npcl'+str(h)]=mean(f['pcl'+str(h)])
   f['cs'+str(h)]=norm(s)*h*torch.tanh(s/(h*norm(s)))
   f['Ncs'+str(h)]=mean(f['cs'+str(h)])
 f['local']=r/(r.view(len(r),-1,3).norm(dim=2,keepdim=True)+g[:,:,None]).expand(-1,-1,3).flatten(1)*g
 f['Nlocal']=mean(f['local'])
 f['actual']=actual
 # Scale with the previous update norm, including a fitted cold-start intercept.
 f['initial']=torch.zeros_like(r);f['initial'][0]=r[0]/g[0]
 ratio=norm(s)/g
 ratio[0]=0
 for key in ['r','Nr','local','Nlocal','cl1','pcl1','Ncl1','Npcl1','cl2','pcl2','Ncl2','Npcl2']:
  f['a'+key]=ratio*f[key]
 F=torch.stack(list(f.values()),dim=1)
 # Gram scaled by target squared norm so every step gets equal weight.
 F=F.double()/d.double().norm(dim=1,keepdim=True).unsqueeze(1)
 H=F@F.transpose(1,2)
 return H,list(f)
for tag in sys.argv[1:]:
 for k in range(605,1201,10):
  p=Path(f'cache/{tag}_{k}.npy')
  while not p.exists():time.sleep(.5)
  A=torch.from_numpy(np.load(p)).cuda()
  H,names=feature(A)
  h=H.cpu().numpy()
  if not np.isfinite(h).all():print('bad',k,np.where(~np.isfinite(h).all(0)));raise ValueError()
  if k%100==5:print(tag,k,flush=True)
  np.save(f'cache/G_{tag}_{k}.npy',h)
  Path('columns').write_text(' '.join(names))
