import sys, json
from pathlib import Path
import numpy as np, torch
import fb
from fb import gpu, pause_if_requested
from sphere import clip,p,th,E,D
from enjade import ShellMaterial
from training.scan_clothtransformer_collision import Probe
from training.clothtransformer_online import AcceptedSample
from nedo.nn.network import LearnedOptimizer
from ls_fast import NativeSearch
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path('.')
zz=np.load('full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
import os,arena
from bulk_energy import ClothBulkEnergy
from enjade.common.fields import Field
view=torch.from_dlpack

from plane_variant import setup,end,dest,check
bodies=setup(bodies)
@torch.no_grad()
def go(tag):
 pcg=tag.startswith('pcg')
 seed=np.load('settled.npz')
 saved=np.load(Path(os.environ['ROTREF'])/'PCG5x8_settled.npz')['q']
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=100 if pcg else 8
 cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 w.set_kinematics(seed['q'][:end].copy(),seed['v'][:end].copy());w.set_targets(np.concatenate([x,bodies[601]]))
 h=o.contact.history
 status=view(o.integration.status);diag=view(o.assembly.data.diagnostic)
 trial=view(o.integration.trial).view(-1,3)
 I=view(o.integration.integers)[0]
 inv=I[Field.fb_inverse].view(torch.float32).double()
 width=I[Field.mesh_width].view(torch.float32).double()
 print('n,inv,width',n,inv,width)
 if pcg:
  free=ClothBulkEnergy(o,trial,n)
  def step():
   o.solve_outer();o.prepare_outer(0)
 else:
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load('../weights_'+tag+'.pt',map_location='cpu',weights_only=True)['network'])
  state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
  state.search=NativeSearch(o,probe)
  old=state.backend.evaluate_native
  def refresh(owner,*,first,refresh=True):
   if refresh:owner.refresh_outer(first)
   old(owner,first=first,refresh=False)
  state.backend.evaluate_native=refresh
  op=state.local.contacts[o];free=op.free
  def step():state.step(False)
 def reset(k):
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  probe.prepare(k)
  if not pcg:state.prepare([0],[0])
 reset(605);check(o);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 import csv
 records=[]
 for k in range(605,806,10):
  pause_if_requested(torch.cuda.synchronize)
  reset(k)
  if k==805:
   before=trial[2141].clone()
   print('start',before*1000)
  for j in range(1,16):
   if k==805:
    from nedo.nn.network import node_features,free_rms
    from nedo.state import History
    before=trial[2141].clone()
    h=state.hist
    last=h.last_gradient
    dx=h.last_update
    g=-state.force()
    if j>1:
     torch.testing.assert_close(last,prev,rtol=0,atol=0)
     torch.testing.assert_close(dx[0,2141],prev_dx,atol=4e-8,rtol=0)
    else:assert last.abs().max()==dx.abs().max()==0
    f,_=node_features(gradient=g,history=h,pinned=state.mask)
    if hasattr(net,'_response_constants'):
     from response import inputs
     f=inputs(g,h,state.mask[None,:,None],free_rms(g,state.mask),h.log_scale.exp(),net._response_constants[0])
    def proposal(hist):
     u,t=net(gradient=g,history=hist,pinned=state.mask,graph=state.graph)
     return u[0,2141,2].item()*1000,t.log_scale.exp()[0,0,2].item()*1000
    u,s=proposal(h)
    stripped,_=proposal(History(torch.zeros_like(last),torch.zeros_like(dx),h.log_scale))
    raw=float(g[0,2141,2]);prev=g.clone()
    row=[j,-raw,-last[0,2141,2].item(),dx[0,2141,2].item()*1000,free_rms(g,state.mask).item(),*f[0,2141,2::3].tolist(),u,s,u/s,stripped]
   graph.replay()
   assert not status[0,2].item() and not diag.any().item() and state.result[0].item()
   if k==805:
    prev_dx=trial[2141]-before
    alpha=state.search.stats[0,0].item()
    assert abs(u*alpha-prev_dx[2].item()*1000)<1.e-4
    records.append(row+[alpha,prev_dx[2].item()*1000,trial[2141,2].item()*1000])
 with open(dest/'history805.csv','w') as f:
  wr=csv.writer(f)
  wr.writerow('outer rhs_z_N prior_rhs_z_N last_update_mm rms_N g_z_feature last_g_z_feature last_dx_z_feature proposed_mm scale_z_mm direction_z no_grad_dx_history_proposed_mm alpha actual_mm z_mm'.split())
  wr.writerows(records)
 print('END',tag,records[-1])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):go('500000')
