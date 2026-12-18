"""Inspect frozen iteration inputs and measure sphere drive responses without advancing the trial."""
import csv,sys,math
from pathlib import Path
import numpy as np
import torch
from nedo.nn.network import MeshGraph, LearnedOptimizer
from nedo.nn.fused import FusedOptimizer
from nedo.state import History
from nedo.config import load_checkpoint,inference_weights
import os
torch.set_grad_enabled(False)
torch.cuda.set_per_process_memory_fraction(.055)
def vec(x):return x.square().sum(-1,keepdim=True).sqrt()
def dot(a,b):return (a*b).sum(-1,keepdim=True)
def sphere(gap,normal,d):
 f=1000*((.002-gap).clamp_min(0)/.002)*(.002-gap).clamp_min(0)
 t=d-dot(d,normal)*normal
 r=vec(t)
 a=(r/(.01/300)).clamp_max(1.)
 slip=.6*f*a*(2-a)*t/r.clamp_min(1.e-30)
 return slip-normal*dot(normal,slip)
def read_pt(p):return torch.load(p,map_location='cuda',weights_only=True)
def total(t):return t.flatten(1).sum(1)
def share(w,m):return total(w*m)/total(w).clamp_min(1.e-30)
def run(ver):
 path=Path(ver+'_trace')
 info=read_pt(path/'info.pt')
 mass=info['mass'][None,:,None]
 n=mass.shape[1]
 mesh=MeshGraph(info['neighbors'],info['ptr'])
 pinned=torch.zeros(n,device="cuda",dtype=torch.bool)
 weights=inference_weights(load_checkpoint(Path(os.environ['O'])/f'checkpoints/2026-12-{ver}.pt'))
 model=LearnedOptimizer(**weights['config']['network']).to('cuda').eval()
 model.load_state_dict(weights['network'])
 net=FusedOptimizer(model,mesh,n)
 rows=[]
 for k in range(605,1201,10):
  z=read_pt(path/f'{k}.pt')
  g,old,applied,x,u,d=z['buf'];p,N,dis=z['ct']; logs=z['logs']
  assert torch.equal(old[1:],g[:-1]) and torch.equal(applied[1:],d[:-1])
  assert torch.equal(x[:-1]+d[:-1],x[1:])
  sc=logs[:,1:2].exp()
  ls=logs[:,:1]
  assert torch.isfinite(g).all() and sc.min()>0
  D=u/sc
  gnorm=g.square().mean((1,2),keepdim=True).sqrt()
  inn=1-torch.tanh(g/(10*gnorm)).square()
  slope=1-D.square()
  dsat=slope<.02;isat=inn<.02
  sp=1-((logs[:,1]-logs[:,0]+1)*.5).square()
  peak=g.abs().flatten(1).argmax(1,keepdim=True)
  def pk(t):return t.flatten(1).gather(1,peak).flatten()
  gap=dot(x-p,N)
  ft=sphere(gap,N,x-z['prev']-dis)
  static=sphere(gap,N,x-z['prev'])
  target=static-ft
  def replay(a):
   return torch.cat([net(gradient=a[j:j+1],history=History(old[j:j+1],applied[j:j+1],ls[j:j+1]),pinned=pinned,graph=mesh)[0] for j in range(15)])
  same=replay(g)
  counter=replay(g+target)
  diff=same-counter
  torque=torch.stack((x[...,2],torch.zeros_like(x[...,0]),-x[...,0]),-1)
  load=(ft*torque).abs()
  influence=torque*diff*mass
  I=total(mass*torque.square())
  contact=gap<.002
  data=dict(peak_scale=pk(g.abs()/gnorm),peak_input=pk(inn),peak_dir=pk(slope),
    frac_input=total(isat)/(3*n),frac_direction=total(dsat)/(3*n),sat_g=share(g.square(),isat),
    mass_dir=share(g.square(),dsat),sat_in_torque=share(load,isat),sat_dir_torque=share(load,dsat),
    sat_both_torque=share(load,isat|dsat),sat_torque_node=share(load,(isat|dsat).any(-1,keepdim=True)),
    sphere_peak=pk(contact.expand_as(g)).float(),sphere_nodes=total(contact),friction_sum=total(vec(ft)),drive_torque=-total(torque*ft),torque_l1=total(load),
    sat_in_signal=share(target.abs()*torque.abs(),isat),sat_dir_signal=share(target.abs()*torque.abs(),dsat),
    sat_signal=share(target.abs()*torque.abs(),dsat|isat),signal_l1=total(target.abs()*torque.abs()),
    work_axis_raw=total(influence),response_l1=total(influence.abs()),response_sat=total(influence.abs()*(isat|dsat)),
    sat_output_weight=share(u.square(),dsat),mismatch_max=(same-u).abs().flatten(1).amax(1),
    scale_um=1e6*sc.flatten(1).mean(1),max_scale_um=1e6*sc.flatten(1).amax(1),
    scale_sat=(sp<.02).float().mean(1),scale_min_slope=sp.amin(1),clamp=(sc>=.0085).float().flatten(1).mean(1),
    step_um=1e6*total(d.square()).div(n).sqrt(),drive_urad=1e6*total(influence)/I,
    incoming_urad=1e6*total(mass*torque*(x-z['prev']))/I,
    corr_urad=1e6*total(mass*torque*d)/I,force_rms=gnorm.flatten()*math.sqrt(3))
  axial=dot(ft,torque).abs()
  forcepart=dot(target,torque).abs()
  data['abs_moment']=total(axial)
  data['abs_drive_moment']=total(forcepart)
  for threshold in (.01,.02,.05,.10):
   mask=((inn<threshold)|(slope<threshold)).any(-1,keepdim=True)
   name=str(int(100*threshold))
   data['muted_tau_'+name]=total(mask*axial)
   data['muted_drive_'+name]=total(mask*forcepart)
  result=torch.stack(list(data.values()),dim=1).cpu().numpy()
  for j,r in enumerate(result):rows.append(dict(frame=k,outer=j+1,**dict(zip(data,r))))
 with open(path/'metrics.csv','w') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 print('saved',ver,len(rows),'max nanometres of replay error',1e9*max(x['mismatch_max'] for x in rows))
for v in sys.argv[1:]:run(v)
