"""Run from ../contact3/official_spin_audit with env.sh sourced and CUDA_VISIBLE_DEVICES=''."""
import csv, os, time
from pathlib import Path
import torch
from nedo.config import load_checkpoint, inference_weights
from nedo.nn.network import MeshGraph, LearnedOptimizer
from nedo.state import History
torch.set_num_threads(6)
torch.set_grad_enabled(False)
here=Path(__file__).resolve().parent
def read(p):
    return torch.load(p,weights_only=True,map_location='cpu')
def norm(a):
    return a.flatten(1).norm(dim=1)
def cos(a,b):
    return (a*b).sum((1,2))/(norm(a)*norm(b)).clamp_min(1e-25)
class BatchMean:
    # Apply the official one-hop mean separately for each frozen state.
    def __init__(self,info):
        self.mesh=MeshGraph(info['neighbors'],info['ptr'])
    def neighbor_mean(self,x):
        return torch.cat([self.mesh.neighbor_mean(t) for t in x.split(self.mesh.row_ptr.numel()-1)])
def run(ver,writer,fp):
    path=here.parent/'contact3/official_spin_audit'/f'{ver}_trace'
    info=read(path/'info.pt')
    mesh=BatchMean(info)
    w=inference_weights(load_checkpoint(Path(os.environ['O'])/f'checkpoints/2026-12-{ver}.pt'))
    model=LearnedOptimizer(**w['config']['network']).eval()
    model.load_state_dict(w['network'])
    t=time.time()
    for frame in range(605,1200,10):
        d=read(path/f'{frame}.pt')
        sel=[0,1,4,14]
        g,old,prev,x,ref,applied=d['buf'][:,sel]
        log=d['logs'][sel,:1]
        pinned=torch.zeros(g.shape[1],dtype=torch.bool)
        def f(b,a=prev,c=g,ls=log):
            u,h=model(gradient=c,history=History(b,a,ls),pinned=pinned,graph=mesh)
            return u,(h.log_scale-ls).mean((1,2)).exp()
        u0,s0=f(old)
        if frame==605:
            u1,s1=f(2*old,c=2*g)
            print(ver,'common x2 max absolute diff', (u1-u0).abs().max().item(),(s1-s0).abs().max().item(),flush=True)
        ratio=norm(old)/norm(g)
        assert ratio.min()>0
        for case,b,a in [('base',old,prev),('same_rms',old/ratio[:,None,None],prev),('half_old',old*.5,prev),('twice_old',old*2,prev),('zero_move',old,torch.zeros_like(prev)),('zero_old',torch.zeros_like(old),prev)]:
            u,s=(u0,s0) if case=='base' else f(b,a)
            metrics=torch.stack([ratio,s,s/s0,norm(u)/norm(u0),cos(u,u0),cos(-g,u),cos(-g,prev),cos(u,prev),norm(u-u0)/norm(u0),norm(u0-ref)/norm(ref)],1)
            for j,r in enumerate(metrics.tolist()):
                writer.writerow([ver,frame,sel[j]+1,case,*r])
        fp.flush()
        if frame%100==5:
            print(ver,frame,time.time()-t,flush=True)
with (here/'probe.csv').open('w') as fp:
    wr=csv.writer(fp)
    wr.writerow('ver frame k case old_g_ratio scale_mult scale_rel norm_rel cos_base cos_down cos_prev_down cos_move change replay_err'.split())
    for ver in ['05','08']:
        run(ver,wr,fp)
