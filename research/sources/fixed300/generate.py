from enjade import Simulation,SimulationCfg,ShellMaterial,ContactSettings
from training.enjade_recorded_rollout import RecordedClip,Physics
import numpy as np, json,gc,os
from pathlib import Path
root=next(Path('../..').glob('publish.*/dataset'))
dest=Path('data')
def simulate(d,r):
 c=RecordedClip(d/r['file'],r);p=Physics(**r['physics'])
 assert p.hz==60
 cfg=SimulationCfg(dt=1/300,sweeps=20)
 cfg.solver.inner=10;cfg.solver.linesearch=False;cfg.solver.hybrid_dat_coordinates='auto'
 mat=ShellMaterial(thickness=p.thickness,young=p.young,density=p.density,bending_modulus=p.young*p.thickness**3*p.bending_scale/(12*(1-.3**2)))
 ct=ContactSettings(normal_form='fb',capacity=65536,margin=p.margin,radius=p.gap,soft_contact_width=p.fb_width,friction=p.friction,stiffness=p.stiffness)
 sim=Simulation(c.scene(material=mat,contact=ct),cfg=cfg,cache_capacity=1<<21)
 w=sim.worlds[0];o=sim._solvers[0]
 q=c.positions[0].copy();v=c.velocities[0].copy()
 w.set_kinematics(q,v)
 def target(k):
  j,t=divmod(k,5)
  return (q if not j else c.targets[j-1])*np.float32(1-t/5)+c.targets[j]*np.float32(t/5)
 w.set_targets(target(1));sim.enable_graph()
 pos=[q];vel=[v];targets=[];counts=[0];rhs=[];aligned=[]
 for k in range(1,181):
  y=target(k);w.set_targets(y)
  sim.step()
  if o.assembly.data.diagnostic.numpy().any():raise RuntimeError('assembly diagnostic')
  pos.append(w.positions().copy());vel.append(w.velocity.numpy().copy());targets.append(y)
  counts.append(int(w.contact_history.control[1].item()))
  rhs.append(o.assembly.data.rhs.numpy().reshape(-1,3).copy())
  aligned.append(o.integration.aligned.numpy()[:,0,:3].copy())
 pos=np.array(pos);vel=np.array(vel);targets=np.array(targets)
 err=float(abs(pos[1:,c.pinned]-targets[:,c.pinned]).max())
 assert np.isfinite(pos).all() and np.isfinite(vel).all()
 print(d.name,r['motion'],r['split'],sum(np.array(counts)>0),max(counts),err,flush=True)
 if max(counts)==0:raise RuntimeError('no contacts')
 name=d.name+'-'+r['file']
 with np.load(d/r['file']) as z:
  np.savez(dest/name,positions=pos,velocities=vel,targets=targets,contact_count=counts,rhs_history=np.array(rhs)[:,None],rhs_positions=np.array(aligned)[:,None],**{key:z[key] for key in ['part_ids','rest','pinned','triangles']})
 row={key:r[key] for key in ['family','root','materials','motion','split','cloth_layers','outer','pcg_inner']}
 row.update(file=name,physics=dict(r['physics'],hz=300.),dt=1/300,frames=len(pos),duration_s=.6,max_target_error_m=err,contact_frames=int(np.count_nonzero(counts)),original=r['file'])
 with open(dest/'manifest.jsonl','a') as f:print(json.dumps(row),file=f)
for j in range(9):
 for i in [4,2,3]:
  d=root/f'extra-{i}'
  r=[r for r in map(json.loads,open(d/'manifest.jsonl')) if r.get('file')][j]
  if (dest/(d.name+'-'+r['file'])).exists():continue
  try:simulate(d,r)
  except RuntimeError as e:print('failed',d.name,r['file'],e,flush=True)
  gc.collect()
