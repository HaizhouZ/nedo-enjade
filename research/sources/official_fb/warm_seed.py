from yielding import pause_if_requested
import torch
from enjade import Simulation,SimulationCfg,ShellMaterial,ContactSettings
from training.enjade_recorded_rollout import RecordedClip,Physics
from types import SimpleNamespace
from dataclasses import asdict
import numpy as np
z=np.load('geom.npz');x=z['x'];body=z['body'];n=len(x);q=np.concatenate([x,body[0]]);v=np.zeros_like(q)
def zup(a):return np.ascontiguousarray(a[..., [0,2,1]]*np.array([1,-1,1],dtype=np.float32))
x=zup(x);body=zup(body);q=zup(q)
th=.001;E=52000.;D=.003*1.1/50
p=Physics(300.,th,.0005,.0001,.0005,E,400.,D*12*(1-.3**2)/(E*th**3),.6,100.)
class Clip(RecordedClip):
 def __init__(self):
  self.rest=q;self.materials=None;self.meta=dict(family='human_prescribed',physics=asdict(p))
  self.fixed=[];self.pinned=np.arange(len(q))>=n;self.labels=(~self.pinned).astype('i')
  for j in range(5):
   lo=j*2601;hi=lo+2601;f=z['f'];f=f[(f[:,0]>=lo)&(f[:,0]<hi)]-lo
   self.fixed.append((SimpleNamespace(vertices=x[lo:hi],faces=f),False,j))
  self.fixed.append((SimpleNamespace(vertices=body[0],faces=z['b']),True,5))
 def timestep(self,frame,dt):return self.state
 def historical_seed(self,frame):return np.zeros_like(q),np.zeros_like(q)
clip=Clip()
def target(i):return np.concatenate([x,body[i]])
if __name__=='__main__':
 mat=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D)
 ct=ContactSettings(normal_form='fb',capacity=65536,margin=p.margin,radius=p.gap,soft_contact_width=p.fb_width,friction=p.friction,stiffness=p.stiffness)
 cfg=SimulationCfg(dt=1/300,sweeps=20);cfg.solver.inner=10;cfg.solver.linesearch=False;cfg.solver.hybrid_dat_coordinates='auto'
 sim=Simulation(clip.scene(material=mat,contact=ct),cfg=cfg,cache_capacity=1<<21)
 w=sim.worlds[0];o=sim._solvers[0];w.set_kinematics(q,v);w.set_targets(target(1));sim.enable_graph()
 for k in range(1,711):
  pause_if_requested(torch.cuda.synchronize)
  w.set_targets(target(k));sim.step()
  if k%60==0:
   a=w.positions(); print(k,np.max(np.abs(a[n:]-body[k])),a[:n,2].min(),o.integration.status[0,1].item(),flush=True)
   assert np.isfinite(a).all() and not o.assembly.data.diagnostic.numpy().any()
 np.savez('warm/710.npz',q=w.positions(),v=w.velocity.numpy(),y=target(711))
