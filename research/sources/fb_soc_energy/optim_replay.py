import torch,numpy as np,os
from pathlib import Path
from nedo.train import runner,load_train_config
from nedo.nn.network import LearnedOptimizer
from yielding import pause_if_requested
root=Path('optimprobe')
s=np.genfromtxt(root/'steps.csv',delimiter=',',names=True)
assert len(s)==900
s=s[s['alpha']==1]
cfg=load_train_config(Path(os.environ['O'])/'train.yaml').train
net=LearnedOptimizer().cuda()
ck=torch.load('train/checkpoint.pt',map_location='cpu',weights_only=True)
net.load_state_dict(ck['network'])
assert ck['step']==500000
o=runner.build_optimizers(net,cfg)
for k in o:o[k].load_state_dict(ck['optimizers'][k])
params=list(net.parameters())
for p in params:p.grad=torch.zeros_like(p)
opt=runner.GraphedOptimizers(o,net,torch.device('cuda'),8)
gs=[p.grad for p in params]
state=[(k,name,val) for k,optimizer in o.items() for st in optimizer.state.values() for name,val in st.items() if torch.is_tensor(val)]
print([(k,op.param_groups[0]['lr']) for k,op in o.items()],[(k,name,str(val.device)) for k,name,val in state[:3]],flush=True)
save=[p.detach().clone() for p in params]
cache=[v.clone() for k,name,v in state]
mu={id(p) for p in o['muon'].param_groups[0]['params']}
mask=torch.cat([torch.full_like(p.flatten(),float(id(p) in mu)) for p in params])
def flat(l):return torch.cat([p.flatten() for p in l])
base=flat(save)
@torch.no_grad()
def update(g,reset=False):
 torch._foreach_copy_(params,save)
 torch._foreach_copy_([v for k,name,v in state],cache)
 if reset:torch._foreach_zero_([v for k,name,v in state if name in ('momentum_buffer','exp_avg')])
 torch._foreach_copy_(gs,[v.view_as(p) for p,v in zip(params,(-8*g).split([p.numel() for p in params]))])
 opt.step(gs,8)
 return flat(params)-base
print('loading',len(s),flush=True)
rows=torch.stack([torch.load(root/f'{int(x["frame"])}_{int(x["outer"])}.pt',map_location='cpu',weights_only=True) for x in s]).cuda()
assert torch.isfinite(rows).all()
unit=lambda g:g/g.norm(dim=-1,keepdim=True).clamp_min(1e-25)
for i in range(4):u=update(unit(rows[0,0]))
print('ready',u.norm().item(),flush=True)
zero=update(torch.zeros_like(base))
rng=np.random.default_rng(317)
out=[];ix=[]
names=['single','batch_raw','batch_unit','actual','muon','adamw','no_first_moment','carry','current_effect','matched_raw','raw_actual']
for rep in range(8):
 for j in range(1,16):
  pause_if_requested(torch.cuda.synchronize)
  order=rng.permutation(np.where(s['outer']==j)[0])
  for l in range(0,len(order),8):
   ii=np.resize(order,len(order)+8)[l:l+8];m=min(8,len(order)-l)
   v=rows[ii];g=v[:,0];r=g.mean(0);gu=unit(g);b=gu.mean(0)
   d=update(b);fresh=update(b,True);dr=update(unit(r)*b.norm());raw=update(r)
   vv=torch.stack([gu,*[w.expand_as(g) for w in (r,b,d,d*mask,d*(1-mask),fresh,zero,d-zero,dr,raw)]],1)
   z=torch.bmm(vv,v.transpose(1,2))
   out.append(torch.stack([z,z/(vv.norm(dim=2)[:,:,None]*v.norm(dim=2)[:,None,:]).clamp_min(1e-30)],-1)[:m])
   ix.extend([(rep,int(i)) for i in ii[:m]])
 print('rep',rep,flush=True)
np.savez(root/'replay.npz',s=s,ix=ix,metrics=torch.cat(out).cpu().numpy(),names=names)
