"""Official checkpoint, energy, GNN and DAT on the recorded obstacle geometry."""
import os,json,math
from pathlib import Path
import numpy as np
from dataclasses import replace
import torch
from nedo.config import load_config,inference_weights,load_checkpoint
from nedo.collision.topology import morton_mesh_permutation
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import State, Control
home=Path(os.environ['O'])
here=Path(__file__).resolve().parent
cfg=load_config(home/'config.yaml')
a=np.load(here/'offgeom.npz')
t=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)
ind=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.long)
def up(p):return p[:,[0,2,1]]*np.array([1.,1.,-1.],dtype=np.float32)
def plate(x,f,depth):
    # The official body queries require a volume for the parity test.
    # Keep the upper obstacle faces unchanged, close its open rim underneath.
    y=x.copy();y[:,2]-=depth
    n=len(y)
    lines=set()
    for tri in f:
        for i,j in zip(tri,np.roll(tri,-1)):
            if (j,i) in lines:lines.remove((j,i))
            else:lines.add((i,j))
    border=[]
    for i,j in sorted(lines):border.extend([(j,i,i+n),(j,i+n,j+n)])
    return np.concatenate((x,y)),np.concatenate((f,f[:,::-1]+n,np.array(border)))
fixed=a['pinned'];cloth=~fixed
X=t(up(a['x'][cloth]));V=t(up(a['v'][cloth]));R=t(up(a['rest'][cloth]));F=ind(a['faces'])
perm,inv,order=morton_mesh_permutation(R,F)
X=X[perm].contiguous();V=V[perm].contiguous();R=R[perm].contiguous();F=inv[F][order].contiguous()
ob,of=plate(a['x'][fixed],a['collider'],1.0e-5)
gr,gf=plate(np.array([[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],np.float32),np.array([[0,1,2],[0,2,3]]),.1)
B=t(up(np.concatenate((ob,gr))));BF=ind(np.concatenate((of,gf+len(ob))))
ctl=Control(B,B)
@torch.no_grad()
def test(stamp,material):
    weights=inference_weights(load_checkpoint(home/'checkpoints'/('2026-12-'+stamp+'.pt')))
    net=LearnedOptimizer(**weights['config']['network']).cuda().eval()
    net.load_state_dict(weights['network'])
    cfgm=cfg.material
    if material=='mu':
        # sensitivity only; the official solver has a single body friction
        cfgm=replace(cfgm,friction=1.4532711236567448,cloth_friction=1.691620317483501)
    sc=replace(cfg.solver,cuda_graph=False,iterations=15)
    m=ModelBuilder(R,F).build(cfgm,cfg.physics,filter_rings=sc.filter_rings)
    w=Solver(m,net,BF,config=sc)
    cap=w.max_log_scale
    out=[]
    for rep in range(3):
        for mode in ('default','no_history_cap'):
            w.max_log_scale=cap if mode=='default' else None
            s=State(X.clone(),V.clone())
            w.prepare(s,ctl)
            def force():return float(w.network_inputs(s,s.candidate)['gradient'][0].square().sum(-1).mean().sqrt())
            row=dict(weight=stamp,material=material,mode=mode,rep=rep,force0=force(),steps=[])
            for k in range(1,16):
                cand=s.candidate.clone()
                prev=s.history.log_scale.clone()
                inputs=w.network_inputs(s,s.candidate)
                dx,h=w.network_update(inputs)
                gain=(h.log_scale-prev).exp().flatten().tolist()
                proposal=dx[0].clone()
                requested=h.log_scale.exp().flatten().tolist()
                res=w.evaluate_update(s,ctl,dx,h,compute_energy=False)
                w.accept(s,res)
                actual=s.candidate-cand
                rr=dict(outer=k,force=force(),scale=requested,history=s.history.log_scale.exp().flatten().tolist(),gain=gain,
                        proposed=float(proposal.norm(dim=-1).max()*1000),accepted=float(actual.norm(dim=-1).max()*1000))
                row['steps'].append(rr)
            print(stamp,material,mode,rep,'initial',row['force0'],'last',rr['force'],'peak scale mm',max(max(z['scale']) for z in row['steps'])*1000,flush=True)
            out.append(row)
    return out
rows=[]
for mat in ['default','mu']:
    for stamp in ('05','08'):
        rows.extend(test(stamp,mat))
        (here/'official_cubic.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
