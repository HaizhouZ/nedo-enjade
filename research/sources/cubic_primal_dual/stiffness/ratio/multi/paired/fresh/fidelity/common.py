import os,sys,json,time
from pathlib import Path
import numpy as np
import torch
from models import loadnet,allpaths
from stable import *
from models import root
sys.path.insert(0,str(root.parents[5]/'contact3/official_spin_audit/balance'))
import run as audit
import nedo
law=sys.argv[1]
assert ('hard_src' in nedo.__file__)==(law=='hard')
saved=audit.native(np.load(audit.base/'rollout/PCG5x8_settled.npz')['q'])
init=torch.from_numpy(np.load(root.parents[5]/'nedo-cubic-capacity/contraction/init.npy')).to(device)
frames=list(range(605,1201,10))
def reset(k):
 x=saved[k-2].clone();v=(saved[k-2]-saved[k-3])*300
 st=audit.setup(x,v,audit.u(k))
 audit.at(st,init[frames.index(k)].clone())
 st.history=w.network.initial_history(st.positions[None])
 return st
def make(key):
 w.network=loadnet(key,LearnedOptimizer,device)
 w._fused_cache=None;w.iteration_graph=None
 out=root/'fidelity'/f'{law}_{key}'
 out.mkdir(exist_ok=True)
 return out
if __name__=='__main__':
 for key in sys.argv[2:]:
  target=make(key)
  for k in frames[::2]+frames[1::2]:
   f=target/f'{k}.pt'
   if f.exists():continue
   st=reset(k);record=[]
   for j in range(15):
    inp=w.network_inputs(st,st.candidate)
    d,h=w.network_update(inp)
    p=st.candidate
    before=st.history.log_scale[0].clone()
    w.accept(st,w.evaluate_update(st,audit.u(k),d,h,compute_energy=False))
    record.append((-inp['gradient'][0],d[0],st.candidate-p,before,st.history.log_scale[0],st.candidate-init[frames.index(k)]))
   z=[torch.stack(v).cpu() for v in zip(*record)]
   assert all(torch.isfinite(u).all() for u in z)
   torch.save(z,f)
   if k%100 in (5,15):print(key,k,z[0].shape)
  torch.save((w.graph.neighbors.cpu(),w.graph.row_ptr.cpu()),target/'edges.pt')
